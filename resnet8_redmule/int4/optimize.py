"""Training-only sequential W4A4 reconstruction and held-out selection."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
from reference import ResNet8, RangeCollector, MAC_NODES, im2col, pack_int4, quantize_activation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "resnet8_baseline/results/official/network.onnx"

class RandomCollector(RangeCollector):
    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng(20261115)
    def observe(self, value):
        self.low = min(self.low, float(value.min()))
        self.high = max(self.high, float(value.max()))
        flat = value.reshape(value.shape[0], -1)
        for row in flat:
            count = min(2048, row.size)
            indices = self.rng.choice(row.size, count, replace=False)
            self.samples.append(row[indices].copy())

def dataset():
    archive = ROOT / "tmp/resnet8-cifar-10-verified.tar.gz"
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest() != "c32a1d4ab5d03f1284b67883e8d87530":
            raise ValueError("Dataset changed")
    with tarfile.open(archive,"r:gz") as tar:
        data = np.concatenate([np.frombuffer(tar.extractfile(f"cifar-10-batches-bin/data_batch_{i}.bin").read(),np.uint8).reshape(-1,3073) for i in range(1,6)])
    calibration = np.sort(np.concatenate([np.flatnonzero(data[:,0]==i)[:100] for i in range(10)]))
    validation = np.sort(np.concatenate([np.flatnonzero(data[:,0]==i)[100:200] for i in range(10)]))
    if set(calibration) & set(validation):
        raise ValueError("Calibration overlaps validation")
    return data, calibration, validation

def infer(model, rows, quantized=True):
    return np.concatenate([model.forward(rows[i:i+32,1:].reshape(-1,3,32,32).astype(np.float32),quantized=quantized)
                           for i in range(0,len(rows),32)])

def weight_mse(matrix):
    maximum = np.max(np.abs(matrix),axis=1)
    best = np.full(matrix.shape[0],np.inf)
    scales = np.ones(matrix.shape[0],np.float32)
    codes = np.zeros_like(matrix,dtype=np.int32)
    for ratio in np.linspace(0.5,1.0,51):
        scale = np.maximum(maximum*ratio/7,np.finfo(np.float32).tiny)
        q = np.clip(np.rint(matrix/scale[:,None]),-7,7).astype(np.int32)
        error = np.mean((matrix-q*scale[:,None])**2,axis=1)
        choose = error<best
        best[choose]=error[choose]
        scales[choose]=scale[choose]
        codes[choose]=q[choose]
    return codes,scales

def set_weight(model,index,codes,scale):
    model.weights[index]["q"] = codes.astype(np.int32)
    model.weights[index]["scale"] = scale.astype(np.float32)
    model.weights[index]["packed"] = pack_int4(codes)

def input_tensor(model,index,image,capture):
    name = model.nodes[index][0].input[0]
    if name==model.model.graph.input[0].name:
        return image
    producers = {n.output[0]:i for i,(n,_) in enumerate(model.nodes)}
    return capture[producers[name]]

def collect_layer(student,teacher,index,rows):
    """Gather quantized-prefix inputs and matching full-precision teacher outputs."""
    inputs=[]
    targets=[]
    selections=[]
    observer=RandomCollector()
    rng=np.random.default_rng(9000+index)
    node,attr=student.nodes[index]
    for begin in range(0,len(rows),32):
        image=rows[begin:begin+32,1:].reshape(-1,3,32,32).astype(np.float32)
        capture={}
        student.forward(image,quantized=True,capture=capture,stop_at=index)
        x=input_tensor(student,index,image,capture)
        y=teacher.forward(image,stop_at=index)
        observer.observe(x)
        inputs.append(x.copy())
        if node.op_type=="Conv":
            y=y.transpose(0,2,3,1)
            per_image=y.shape[1]*y.shape[2]
            choose=np.concatenate([b*per_image+rng.choice(per_image,min(32,per_image),replace=False)
                                   for b in range(y.shape[0])])
            y=y.reshape(-1,y.shape[-1])[choose]
        else:
            choose=np.arange(len(y))
        targets.append(y)
        selections.append(choose)
    return inputs,np.concatenate(targets),selections,observer.finish("mse")

def matrices(model,index,inputs,selections,params):
    node,attrs=model.nodes[index]
    collected=[]
    for x,indices in zip(inputs,selections):
        q=quantize_activation(x,params).astype(np.int32)-params["zero_point"]
        if node.op_type=="Conv":
            kernel=tuple(model.constants[node.input[1]].shape[2:])
            matrix,_=im2col(q,kernel,attrs.get("strides",[1,1]),attrs.get("pads",[0,0,0,0]))
        else:
            matrix=q
        collected.append(matrix[indices].astype(np.float64)*params["scale"])
    return np.concatenate(collected)

def fit_quantized_weights(x,y,original,regularization):
    """Ridge teacher reconstruction followed by covariance-weighted INT4 rounding."""
    mean_x=x.mean(axis=0)
    mean_y=y.mean(axis=0)
    xc=x-mean_x
    yc=y-mean_y
    covariance=xc.T@xc/len(x)
    cross=xc.T@yc/len(x)
    damping=regularization*max(float(np.trace(covariance)/len(covariance)),1e-8)
    h=covariance+np.eye(len(covariance))*damping
    cross_regularized=cross+damping*original.T
    fitted=np.linalg.solve(h,cross_regularized).T
    codes,scales=weight_mse(fitted.astype(np.float32))
    # Optimize each integer coordinate under the output-MSE quadratic objective.
    qweight=codes*scales[:,None]
    gradient=qweight@h-cross_regularized.T
    for sweep in range(4):
        for k in np.argsort(-np.diag(h)):
            optimum=qweight[:,k]-gradient[:,k]/h[k,k]
            new_codes=np.clip(np.rint(optimum/scales),-7,7).astype(np.int32)
            delta=new_codes*scales-qweight[:,k]
            codes[:,k]=new_codes
            qweight[:,k]+=delta
            gradient+=delta[:,None]*h[k:k+1,:]
        numerator=np.einsum("mk,km->m", codes, cross_regularized)
        denominator=np.sum((codes@h)*codes,axis=1)
        next_scales=np.maximum(numerator/np.maximum(denominator,1e-30),1e-12)
        scales=next_scales.astype(np.float32)
        qweight=codes*scales[:,None]
        gradient=qweight@h-cross_regularized.T
    bias=mean_y-mean_x@qweight.T
    mse=float(np.mean((x@qweight.T+bias-y)**2))
    return codes,scales,bias.astype(np.float32),mse

def calibrate_sequential(model,teacher,rows,method,regularization,out):
    diagnostics=[]
    for index in MAC_NODES:
        inputs,y,selected,params=collect_layer(model,teacher,index,rows)
        model.activation[str(index)]=params
        x=matrices(model,index,inputs,selected,params)
        node=model.nodes[index][0]
        bias=model.constants[node.input[2]]
        if method=="reconstruct":
            codes,scales,new_bias,error=fit_quantized_weights(x,y,model.weights[index]["float"],regularization)
            set_weight(model,index,codes,scales)
            model.bias_correction[index]=(new_bias-bias).astype(np.float32)
        else:
            weight=model.weights[index]
            prediction=x@(weight["q"]*weight["scale"][:,None]).T+bias
            correction=(y-prediction).mean(axis=0).astype(np.float32)
            model.bias_correction[index]=correction
            error=float(np.mean((prediction+correction-y)**2))
        diagnostics.append(dict(node=index,teacher_output_mse=error,activation=params,
                                bias_correction_norm=float(np.linalg.norm(model.bias_correction[index]))))
        print("Layer",index,"MSE",error,flush=True)
    (out/"layer_fit.json").write_text(json.dumps(diagnostics,indent=2)+"\n")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--method",choices=["bias","reconstruct"],default="reconstruct")
    parser.add_argument("--regularization",type=float,default=0.01)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data,cal,val=dataset()
    teacher=ResNet8(MODEL)
    model=ResNet8(MODEL)
    model.load_quantization(HERE/"results")
    baseline=infer(model,data[val])
    print("Baseline heldout",int((baseline.argmax(1)==data[val,0]).sum()),"/1000",flush=True)
    for index in MAC_NODES:
        codes,scale=weight_mse(model.weights[index]["float"])
        set_weight(model,index,codes,scale)
    calibrate_sequential(model,teacher,data[cal],args.method,args.regularization,args.output)
    model.export(args.output,dict(split="train",indices=cal.tolist(),validation_indices=val.tolist(),
                 method=args.method,regularization=args.regularization,activation_sampling="2048 random elements/image"))
    # Fresh load must reproduce optimized artifact, including bias correction.
    loaded=ResNet8(MODEL)
    loaded.load_quantization(args.output)
    np.testing.assert_array_equal(infer(model,data[cal[:32]]), infer(loaded,data[cal[:32]]))
    scores=infer(loaded,data[val])
    np.savez(args.output/"validation_outputs.npz",scores=scores,labels=data[val,0],indices=val)
    result=dict(split="CIFAR-10 train heldout",samples=len(val),correct=int((scores.argmax(1)==data[val,0]).sum()),
                baseline_correct=int((baseline.argmax(1)==data[val,0]).sum()),method=args.method,
                regularization=args.regularization,calibration_samples=len(cal))
    (args.output/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":main()