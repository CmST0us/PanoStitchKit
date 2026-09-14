"""Isolate NNFlow correlation resampling before changing the recurrent model.

Requires coremltools/numpy on macOS. Writes new .mlpackage files and JSON only
inside a fresh output directory. Synthetic inputs use the two real tensor shapes;
these measurements are not full-model or temporal quality validation.
"""
import argparse
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def program(batch, height, width, gathered, target=ct.target.iOS16):
    @mb.program(input_specs=[mb.TensorSpec((batch, 1, height, width), dtype=types.fp16),
                             mb.TensorSpec((batch, 9, 9, 2), dtype=types.fp16)],
                opset_version=target)
    def main(image, coordinates):
        if not gathered:
            return mb.resample(x=image, coordinates=coordinates, sampling_mode="bilinear",
                               padding_mode="constant", padding_value=np.float16(0.0),
                               coordinates_mode="normalized_minus_one_to_one", align_corners=True)
        # Four bounded gathers: no large batch resample. Use float32 for address
        # arithmetic and accumulate before the original fp16 output boundary.
        coord = mb.cast(x=coordinates, dtype="fp32")
        xy = mb.mul(x=mb.add(x=coord, y=1.0),
                    y=np.array([(width-1)*0.5, (height-1)*0.5], np.float32))
        x, y = mb.split(x=xy, num_splits=2, axis=-1)
        x = mb.reshape(x=x, shape=(batch, 81))
        y = mb.reshape(x=y, shape=(batch, 81))
        x0, y0 = mb.floor(x=x), mb.floor(x=y)
        dx, dy = mb.sub(x=x, y=x0), mb.sub(x=y, y=y0)
        flat = mb.reshape(x=mb.cast(x=image, dtype="fp32"), shape=(batch*height*width,))
        offsets = (np.arange(batch, dtype=np.int32)*height*width).reshape(batch, 1)

        def corner(xx, yy):
            good = mb.logical_and(x=mb.logical_and(x=mb.greater_equal(x=xx,y=0.0),
                                                   y=mb.less(x=xx,y=float(width))),
                                  y=mb.logical_and(x=mb.greater_equal(x=yy,y=0.0),
                                                   y=mb.less(x=yy,y=float(height))))
            xx=mb.select(cond=good,a=xx,b=0.0)
            yy=mb.select(cond=good,a=yy,b=0.0)
            cx = mb.cast(x=mb.clip(x=xx,alpha=0.0,beta=float(width-1)),dtype="int32")
            cy = mb.cast(x=mb.clip(x=yy,alpha=0.0,beta=float(height-1)),dtype="int32")
            at = mb.add(x=mb.add(x=cx,y=mb.mul(x=cy,y=width)),y=offsets)
            value=mb.gather(x=flat,indices=at,axis=0)
            return mb.select(cond=good,a=value,b=0.0)

        x1,y1=mb.add(x=x0,y=1.0),mb.add(x=y0,y=1.0)
        top=mb.add(x=mb.mul(x=corner(x0,y0),y=mb.sub(x=1.0,y=dx)),
                   y=mb.mul(x=corner(x1,y0),y=dx))
        bottom=mb.add(x=mb.mul(x=corner(x0,y1),y=mb.sub(x=1.0,y=dx)),
                      y=mb.mul(x=corner(x1,y1),y=dx))
        result=mb.add(x=mb.mul(x=top,y=mb.sub(x=1.0,y=dy)),y=mb.mul(x=bottom,y=dy))
        return mb.cast(x=mb.reshape(x=result,shape=(batch,1,9,9)),dtype="fp16")
    return main


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--iterations",type=int,default=30)
    args=parser.parse_args()
    if args.iterations<1: parser.error("iterations must be positive")
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(8127)
    results=[]
    for batch,height,width in ((288,6,48),(1152,12,96)):
        inputs={"image":rng.normal(size=(batch,1,height,width)).astype(np.float16),
                "coordinates":rng.uniform(-1.5,1.5,(batch,9,9,2)).astype(np.float16)}
        reference=None
        for gathered in (False,True):
            name=f"b{batch}-"+("gather" if gathered else "resample")
            converted=ct.convert(program(batch,height,width,gathered),convert_to="mlprogram",
                                 minimum_deployment_target=ct.target.iOS16,
                                 compute_precision=ct.precision.FLOAT32,
                                 skip_model_load=True)
            path=args.output/(name+".mlpackage"); converted.save(str(path))
            for policy,units in (("all",ct.ComputeUnit.ALL),("gpu",ct.ComputeUnit.CPU_AND_GPU)):
                model=ct.models.MLModel(str(path),compute_units=units)
                times=[]
                for iteration in range(args.iterations+5):
                    start=time.perf_counter();prediction=model.predict(inputs)
                    elapsed=(time.perf_counter()-start)*1000
                    if iteration>=5:times.append(elapsed)
                output=next(iter(prediction.values())).astype(np.float32)
                if not np.isfinite(output).all():raise ValueError("nonfinite output")
                if reference is None:reference=output.copy()
                delta=output-reference
                result=dict(name=name,policy=policy,mean_ms=float(np.mean(times)),
                            median_ms=float(np.median(times)),max_abs=float(np.max(np.abs(delta))),
                            rms=float(np.sqrt(np.mean(delta*delta))),exact=bool(np.array_equal(reference,output)))
                results.append(result);print(json.dumps(result),flush=True)
                (args.output/"results.json").write_text(json.dumps(results,indent=2))
    print("Synthetic subgraph only; require real recurrent-model validation before adoption.")

if __name__=="__main__":main()
