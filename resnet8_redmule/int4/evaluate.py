"""Calibrate the pinned W4A4 reference on train data, evaluate CIFAR-10 test."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time
import numpy as np
from reference import ResNet8, RangeCollector, MAC_NODES

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
def main():
    OUT.mkdir(exist_ok=True)
    archive = ROOT / "tmp/resnet8-cifar-10-verified.tar.gz"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != "c32a1d4ab5d03f1284b67883e8d87530":
            raise ValueError("Dataset identity mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        train = np.concatenate([np.frombuffer(tar.extractfile(f"cifar-10-batches-bin/data_batch_{i}.bin").read(),np.uint8).reshape(-1,3073) for i in range(1,6)])
        test = np.frombuffer(tar.extractfile("cifar-10-batches-bin/test_batch.bin").read(),np.uint8).reshape(-1,3073)
    indices = np.sort(np.concatenate([np.flatnonzero(train[:,0]==i)[:100] for i in range(10)]))
    model = ResNet8(ROOT / "resnet8_baseline/results/official/network.onnx")
    observers = {i:RangeCollector() for i in MAC_NODES}
    for begin in range(0,1000,32):
        x = train[indices[begin:begin+32],1:].reshape(-1,3,32,32).astype(np.float32)
        model.forward(x,observers=observers)
        if begin % 256 == 0: print("Calibration",begin,flush=True)
    model.activation = {str(i):o.finish("mse") for i,o in observers.items()}
    model.export(OUT,dict(split="train",indices=indices.tolist(),samples=1000,
                 method="sampled_activation_mse",dataset_md5="c32a1d4ab5d03f1284b67883e8d87530"))
    # Evaluate the serialized packed weights/scales through a fresh interpreter.
    model = ResNet8(ROOT / "resnet8_baseline/results/official/network.onnx")
    model.load_quantization(OUT)
    scores=[]
    t=time.monotonic()
    for begin in range(0,10000,32):
        x=test[begin:begin+32,1:].reshape(-1,3,32,32).astype(np.float32)
        scores.append(model.forward(x,quantized=True))
        if begin % 1024 == 0: print("Test",begin,flush=True)
    scores=np.concatenate(scores)
    predicted=scores.argmax(axis=1)
    correct=int((predicted==test[:,0]).sum())
    np.savez(OUT/"outputs.npz",scores=scores,labels=test[:,0],indices=np.arange(10000))
    with (ROOT/"resnet8_redmule/results/cifar10-predictions.csv").open() as f: baseline=list(csv.DictReader(f))
    if len(baseline)!=10000 or any(int(r["index"])!=i or int(r["label"])!=int(test[i,0]) for i,r in enumerate(baseline)):
        raise ValueError("Baseline alignment mismatch")
    with (OUT/"predictions.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["index","label","w4a4","golden","spatz","redmule_allconv"])
        for i,r in enumerate(baseline):writer.writerow([i,int(test[i,0]),int(predicted[i]),r["golden"],r["spatz"],r["redmule_allconv"]])
    report=dict(dataset="CIFAR-10 test",samples=10000,correct=correct,top1_percent=correct/100,
                model_sha256=model.sha256,backend="NumPy CPU INT32 MAC",
                quantization="W4A4 Conv/Gemm, FP32 other ops",calibration_samples=1000,
                calibration_split="train",activation_calibration="sampled MSE clipping",
                matched_top1={k:int((predicted==np.array([int(r[k]) for r in baseline])).sum()) for k in ["golden","spatz","redmule_allconv"]},
                per_class_correct=[int(((predicted==test[:,0]) & (test[:,0]==i)).sum()) for i in range(10)],
                inference_seconds=time.monotonic()-t,python=sys.version,numpy=np.__version__,
                packed_weight_bytes=sum(w["packed"].nbytes for w in model.weights.values()),
                weight_values=sum(int(np.prod(w["shape"])) for w in model.weights.values()))
    (OUT/"accuracy.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()