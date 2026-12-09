"""Independent checks for nibble encoding, integer convolution and graph semantics."""
import argparse
import json
from pathlib import Path
import tarfile
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper, TensorProto
from reference import ResNet8, pack_int4, unpack_int4, im2col, activation_parameters, quantize_activation

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--artifact",type=Path,default=Path(__file__).parent/"results")
    artifact=parser.parse_args().artifact
    root=Path(__file__).resolve().parents[2]
    model=ResNet8(root/"resnet8_baseline/results/official/network.onnx")
    odd=np.arange(-8,8,dtype=np.int8).tolist()+[-7]
    assert np.array_equal(unpack_int4(pack_int4(odd),(17,)),odd)
    p=activation_parameters(-2,3)
    assert quantize_activation(np.array([0],np.float32),p)[0]==p["zero_point"]
    rng=np.random.default_rng(420)
    x=rng.integers(-8,8,size=(2,3,7,8),dtype=np.int32)-3
    w=rng.integers(-7,8,size=(4,3,3,3),dtype=np.int32)
    mat,(batch,oh,ow)=im2col(x,(3,3),[2,2],[1,1,1,1])
    result=(mat@w.reshape(4,-1).T).reshape(batch,oh,ow,4)
    for b in range(batch):
        for h in range(oh):
            for u in range(ow):
                for c in range(4):
                    acc=0
                    for k in range(3):
                        for i in range(3):
                            for j in range(3):
                                y0,x0=h*2+i-1,u*2+j-1
                                if 0<=y0<7 and 0<=x0<8:acc+=int(x[b,k,y0,x0])*int(w[c,k,i,j])
                    assert int(result[b,h,u,c])==acc
    # Promote the same rounded FP16 constants and interfaces to FP32 for an
    # independent ORT check of this interpreter's non-quantized graph semantics.
    graph=onnx.load(model.path)
    for tensor in graph.graph.initializer:
        if tensor.data_type==TensorProto.FLOAT16:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32),tensor.name))
    for value in list(graph.graph.input)+list(graph.graph.output)+list(graph.graph.value_info):
        if value.type.tensor_type.elem_type==TensorProto.FLOAT16:value.type.tensor_type.elem_type=TensorProto.FLOAT
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session=ort.InferenceSession(graph.SerializeToString(),options,providers=["CPUExecutionProvider"])
    with tarfile.open(root/"tmp/resnet8-cifar-10-verified.tar.gz","r:gz") as tar:
        records=np.frombuffer(tar.extractfile("cifar-10-batches-bin/data_batch_1.bin").read(),np.uint8).reshape(10000,3073)
    maxerr=0.
    for row in records[:8]:
        x=row[1:].reshape(1,3,32,32).astype(np.float32)
        expected=session.run(None,{session.get_inputs()[0].name:x})[0]
        got=model.forward(x)
        np.testing.assert_allclose(got,expected,rtol=0.003,atol=1e-4)
        assert got.argmax()==expected.argmax()
        maxerr=max(maxerr,float(abs(got-expected).max()))
    model.load_quantization(artifact)
    # Test an actual quantized first layer against scalar arithmetic including bias/scales.
    x=records[0,1:].reshape(1,3,32,32).astype(np.float32)
    capture={}
    model.forward(x,quantized=True,capture=capture)
    q=quantize_activation(x,model.activation["0"]).astype(np.int32)-model.activation["0"]["zero_point"]
    weights=model.weights[0]
    w=weights["q"].reshape(16,3,3,3)
    bias=model.constants[model.nodes[0][0].input[2]]
    for c,h,u in [(0,0,0),(15,31,31),(7,12,15)]:
        acc=0
        for k in range(3):
            for i in range(3):
                for j in range(3):
                    y0,x0=h+i-1,u+j-1
                    if 0<=y0<32 and 0<=x0<32:acc+=int(q[0,k,y0,x0])*int(w[c,k,i,j])
        expected=np.float32(acc)*(weights["scale"][c]*np.float32(model.activation["0"]["scale"]))+bias[c]
        if 0 in model.bias_correction:
            expected=expected+model.bias_correction[0][c]
        assert expected==capture[0][0,c,h,u]
    report=dict(packing_roundtrip=True,affine_zero=True,scalar_int32_conv=True,
                fp32_vs_ort_training_images=8,fp32_vs_ort_max_abs=maxerr,
                actual_quantized_firstconv_scalar_check=True,
                quantified_nodes=list(model.weights),onnxruntime=ort.__version__)
    (artifact/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()