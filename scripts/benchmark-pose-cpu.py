"""Compare pretrained pose models/backends on identical prepared RGB tensors (Pi only)."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_device import reserve_offline_device

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rgb',type=Path,required=True)
    p.add_argument('--onnx',type=Path,required=True)
    p.add_argument('--tiny',type=Path,required=True)
    p.add_argument('--ncnn-param',type=Path,required=True)
    p.add_argument('--ncnn-bin',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    with reserve_offline_device():
        run(a)


def run(a):
    import numpy as np
    import onnxruntime as ort
    import ncnn

    a.output.mkdir(parents=True, exist_ok=False)
    raw=np.fromfile(a.rgb,dtype=np.uint8).reshape(-1,256,192,3)
    inputs=np.ascontiguousarray(((raw.astype(np.float32)-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)).transpose(0,3,1,2))
    report={'scope':'single model, host input/output included; excludes detection/preprocessing/web',
            'hashes':{key:hashlib.sha256(getattr(a,key).read_bytes()).hexdigest() for key in ('rgb','onnx','tiny','ncnn_param','ncnn_bin')},
            'warmup':8,'timed_runs':80,'ort_version':ort.__version__,'runs':[]}
    configs=[('ort_s',2),('ncnn_s',2),('ort_t',2),('ort_s',1),('ncnn_s',1),('ort_s',4),('ncnn_s',4)]
    reference=None
    for repeat in range(3):
        for backend,threads in configs[repeat:]+configs[:repeat]:
            loaded=time.perf_counter()
            if backend.startswith('ort'):
                options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
                options.add_session_config_entry('session.intra_op.allow_spinning','0')
                options.add_session_config_entry('session.inter_op.allow_spinning','0')
                model=a.tiny if backend=='ort_t' else a.onnx
                session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
                def infer(x):return session.run(None,{session.get_inputs()[0].name:x})
            else:
                net=ncnn.Net();net.opt.num_threads=threads;net.opt.use_vulkan_compute=False
                net.opt.use_fp16_storage=False;net.opt.use_fp16_packed=False;net.opt.use_fp16_arithmetic=False;net.opt.use_bf16_storage=False
                if net.load_param(str(a.ncnn_param)) != 0 or net.load_model(str(a.ncnn_bin)) != 0:
                    raise RuntimeError("Failed to load ncnn model")
                def infer(x):
                    with net.create_extractor() as ex:
                        if ex.input('in0', ncnn.Mat(x,batch_index=0).clone()) != 0:
                            raise RuntimeError("Failed to set ncnn input")
                        c,y=ex.extract('out0')
                        if c != 0:
                            raise RuntimeError("Failed to extract ncnn out0")
                        c,z=ex.extract('out1')
                        if c != 0:
                            raise RuntimeError("Failed to extract ncnn out1")
                        return [y.numpy(batch_index=0).copy(),z.numpy(batch_index=0).copy()]
            load_ms=(time.perf_counter()-loaded)*1000
            for i in range(8):infer(inputs[i%len(inputs):i%len(inputs)+1])
            before=int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
            durations=[]
            for i in range(80):
                start=time.perf_counter();infer(inputs[i%len(inputs):i%len(inputs)+1]);durations.append((time.perf_counter()-start)*1000)
            values=[infer(x[None]) for x in inputs]
            outputs=[np.stack([pair[j].reshape(17,-1) for pair in values]) for j in range(2)]
            if outputs[0].shape != (len(inputs),17,384) or outputs[1].shape != (len(inputs),17,512):
                raise ValueError("Unexpected pose output shape")
            if not all(np.isfinite(x).all() for x in outputs):
                raise ValueError("Non-finite pose output")
            if reference is None:reference=outputs
            xy=lambda o:np.stack([o[0].argmax(-1),o[1].argmax(-1)],axis=-1)/2
            distances=np.linalg.norm(xy(reference)-xy(outputs),axis=-1)
            confidence=lambda o:np.minimum(o[0].max(-1),o[1].max(-1))
            valid=(confidence(reference)>.3)&(confidence(outputs)>.3)
            row={'backend':backend,'threads':threads,'repeat':repeat+1,'mean_ms':statistics.mean(durations),
                 'p95_ms':float(np.percentile(durations,95)),'model_calls_per_s':1000/statistics.mean(durations),
                 'load_ms':load_ms,'temperature_before':before,'temperature_after':int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000,
                 'mean_keypoint_delta_input_px':float(distances.mean()),'max_keypoint_delta_input_px':float(distances.max()),
                 'visible_points':int(valid.sum()),'visible_mean_delta_px':float(distances[valid].mean()) if valid.any() else None,
                 'tensor_max_abs_diff':max(float(np.abs(x-y).max()) for x,y in zip(reference,outputs)),
                 'note':'agreement with ORT-s, not ground-truth accuracy'}
            if repeat==0:np.savez(a.output/f'{backend}-threads{threads}.npz',simcc_x=outputs[0],simcc_y=outputs[1])
            report['runs'].append(row);(a.output/'summary.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(row),flush=True)
            del infer
            if backend.startswith('ort'):del session
            else:net.clear();del net
            gc.collect()

if __name__ == '__main__':
    try:
        main()
    except RuntimeError as exc:
        sys.exit(str(exc))
