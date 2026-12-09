"""Select using held-out training images, then evaluate once on the test split."""
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import numpy as np
from reference import ResNet8, MAC_NODES
from optimize import HERE, ROOT, MODEL, dataset, infer

def main():
    candidates=["optimized_bias","optimized_reconstruct"]
    reports={name:json.loads((HERE/name/"validation.json").read_text()) for name in candidates}
    chosen=max(candidates,key=lambda name:reports[name]["correct"])
    artifact=HERE/chosen
    out=HERE/"optimized_results"
    out.mkdir(exist_ok=True)
    metadata=json.loads((artifact/"calibration.json").read_text())
    if set(metadata["calibration"]["indices"]) & set(metadata["calibration"]["validation_indices"]):
        raise ValueError("Overlapping training splits")
    selection=dict(criterion="maximum heldout training Top-1, before test evaluation",
                   validation=reports,chosen=chosen,source_model_sha256=metadata["model_sha256"],
                   weight_sha256=hashlib.sha256((artifact/"weights_int4.npz").read_bytes()).hexdigest(),
                   calibration_sha256=hashlib.sha256((artifact/"calibration.json").read_bytes()).hexdigest())
    (out/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
    model=ResNet8(MODEL)
    model.load_quantization(artifact)
    for index in MAC_NODES:
        w=model.weights[index]
        assert w["q"].dtype==np.int32 and w["q"].min()>=-7 and w["q"].max()<=7
        assert w["packed"].size==(int(np.prod(w["shape"]))+1)//2
    data,cal,val=dataset()
    probe=data[cal[:32]]
    expected=infer(model,probe)
    with tempfile.TemporaryDirectory() as tmp:
        model.export(tmp,metadata["calibration"])
        restored=ResNet8(MODEL)
        restored.load_quantization(tmp)
        np.testing.assert_array_equal(expected,infer(restored,probe))
    # Loading the original artifact into the same instance must clear corrections.
    model.load_quantization(HERE/"results")
    assert not model.bias_correction
    baseline=ResNet8(MODEL)
    baseline.load_quantization(HERE/"results")
    np.testing.assert_array_equal(infer(model,probe),infer(baseline,probe))
    model.load_quantization(artifact)
    float_model=ResNet8(MODEL)
    validation_fp32=infer(float_model,data[val],quantized=False)
    print("Selected",chosen,"FP32 heldout",int((validation_fp32.argmax(1)==data[val,0]).sum()),flush=True)
    with tarfile.open(ROOT/"tmp/resnet8-cifar-10-verified.tar.gz","r:gz") as tar:
        test=np.frombuffer(tar.extractfile("cifar-10-batches-bin/test_batch.bin").read(),np.uint8).reshape(-1,3073)
    scores=[]
    fp32=[]
    for start in range(0,len(test),32):
        batch=test[start:start+32]
        scores.append(infer(model,batch))
        fp32.append(infer(float_model,batch,quantized=False))
        if start%1024==0:print("Test",start,flush=True)
    scores=np.concatenate(scores)
    fp32=np.concatenate(fp32)
    predictions=scores.argmax(1)
    with (HERE/"results/predictions.csv").open() as f: old=list(csv.DictReader(f))
    assert len(old)==len(test) and all(int(r["index"])==i and int(r["label"])==int(test[i,0]) for i,r in enumerate(old))
    with (out/"predictions.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["index","label","w4a4_original","w4a4_optimized","fp32_interpreter","golden","spatz","redmule_allconv"])
        for i,row in enumerate(old):
            writer.writerow([i,int(test[i,0]),row["w4a4"],int(predictions[i]),int(fp32[i].argmax()),row["golden"],row["spatz"],row["redmule_allconv"]])
    np.savez(out/"outputs.npz",scores=scores,fp32_scores=fp32,labels=test[:,0],indices=np.arange(len(test)))
    correct=int((predictions==test[:,0]).sum())
    original=sum(int(row["w4a4"])==int(row["label"]) for row in old)
    result=dict(dataset="CIFAR-10 test",samples=len(test),chosen=chosen,
                original_correct=original,optimized_correct=correct,
                original_top1_percent=original/100,optimized_top1_percent=correct/100,
                improvement_percentage_points=(correct-original)/100,
                fp32_interpreter_correct=int((fp32.argmax(1)==test[:,0]).sum()),
                per_class_correct=[int(((predictions==test[:,0])&(test[:,0]==i)).sum()) for i in range(10)],
                source_model_sha256=model.sha256,weight_bits=4,activation_bits=4,accumulator="INT32",
                mac_nodes=list(MAC_NODES),non_mac_precision="FP32 including corrected bias",
                calibration_count=1000,validation_count=1000,
                roundtrip_bit_equal=True,reference_backend="NumPy CPU")
    (out/"accuracy.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()