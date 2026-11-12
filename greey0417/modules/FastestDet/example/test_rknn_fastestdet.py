import argparse
import cv2, numpy as np, time
from rknn.api import RKNN
# python test_rknn_fastestdet.py  --onnx cocoFastestDet_plus.onnx --image 3.jpg --labels category.names --pc-sim --int8
'''
(mmdeploy310) xdu@xdu:~/智能座舱项目/mmdeploy-main/rknn-toolkit2/onnx-runtime-fastestdet$ python test_rknn_fastestdet.py  --onnx cocoFastestDet_plus.onnx --ir-image 1.jpg --labels category.names --pc-sim --int8
I rknn-toolkit2 version: 2.3.2
I Loading : 100%|█████████████████████████████████████████████| 141/141 [00:00<00:00, 240307.54it/s]
I OpFusing 0: 100%|█████████████████████████████████████████████| 100/100 [00:00<00:00, 1898.87it/s]
I OpFusing 1 : 100%|█████████████████████████████████████████████| 100/100 [00:00<00:00, 826.63it/s]
I OpFusing 0 : 100%|█████████████████████████████████████████████| 100/100 [00:00<00:00, 407.98it/s]
I OpFusing 1 : 100%|█████████████████████████████████████████████| 100/100 [00:00<00:00, 394.84it/s]
I OpFusing 2 : 100%|█████████████████████████████████████████████| 100/100 [00:00<00:00, 290.95it/s]
I rknn building ...
I rknn building done.
I Target is None, use simulator!
I GraphPreparing : 100%|████████████████████████████████████████| 182/182 [00:00<00:00, 7640.43it/s]
I SessionPreparing : 100%|██████████████████████████████████████| 182/182 [00:00<00:00, 6282.46it/s]
infer time: 101.43 ms
saved result_rknn.jpg, dets=5


'''
def sigmoid(x): return 1. / (1 + np.exp(-x))
def tanh(x):    return 2. / (1 + np.exp(-2 * x)) - 1

def preprocess(img, size=(480, 480), use_int8=False):
    out = cv2.resize(img, size, cv2.INTER_AREA)
    out = out.transpose(2,0,1).reshape(1,3,size[1],size[0])
    if use_int8:
        return out.astype('uint8')   # INT8量化模型：保持原始0-255输入
    else:
        return (out / 255.0).astype('float32')

def nms(dets, thresh=0.45):
    if len(dets)==0: return dets
    dets = dets[np.argsort(-dets[:,4])]
    keep=[]
    while len(dets)>0:
        keep.append(dets[0])
        if len(dets)==1: break
        x1,y1,x2,y2 = dets[0,:4]
        xx1=np.maximum(x1,dets[1:,0]); yy1=np.maximum(y1,dets[1:,1])
        xx2=np.minimum(x2,dets[1:,2]); yy2=np.minimum(y2,dets[1:,3])
        w=np.maximum(0,xx2-xx1+1); h=np.maximum(0,yy2-yy1+1)
        iou = (w*h)/((x2-x1+1)*(y2-y1+1)+(dets[1:,2]-dets[1:,0]+1)*(dets[1:,3]-dets[1:,1]+1)-w*h)
        dets = dets[1:][iou<=thresh]
    return np.array(keep)

def postprocess(feat, orig_hw, conf_thresh=0.65):
    H,W,_ = orig_hw
    fm = feat.transpose(1,2,0)  # HxWxC
    fh,fw,_ = fm.shape
    preds=[]
    for h in range(fh):
        for w in range(fw):
            d = fm[h,w]
            obj, cls_score = d[0], d[5:].max()
            score = (obj**0.6)*(cls_score**0.4)
            if score < conf_thresh: continue
            cls_id = np.argmax(d[5:])
            x_off,y_off = tanh(d[1]), tanh(d[2])
            bw,bh = sigmoid(d[3]), sigmoid(d[4])
            cx = (w + x_off)/fw; cy = (h + y_off)/fh
            x1 = int((cx-0.5*bw)*W); y1=int((cy-0.5*bh)*H)
            x2 = int((cx+0.5*bw)*W); y2=int((cy+0.5*bh)*H)
            preds.append([x1,y1,x2,y2,score,cls_id])
    if not preds: return np.empty((0,6))
    return nms(np.array(preds))

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cocoFastestDet_plus.rknn')
    ap.add_argument('--onnx', default='cocoFastestDet_plus.onnx',
                    help='ONNX path for PC simulation (load_onnx+build).')
    ap.add_argument('--image', default='3.jpg')
    ap.add_argument('--labels', default='category.names')
    ap.add_argument('--img-size', type=int, nargs=2, default=[480, 480])
    ap.add_argument('--target', default='rk3576',
                    help='NPU target, e.g. rk3576/rk3588/rv1126. Required when using load_rknn.')
    ap.add_argument('--pc-sim', action='store_true',
                    help='Run on PC simulator: load ONNX, build, init_runtime(target=None)')
    ap.add_argument('--conf', type=float, default=0.65)
    ap.add_argument('--nms', type=float, default=0.45)
    ap.add_argument('--int8', action='store_true',
                    help='Use INT8 input path (uint8 NCHW, no /255). Match quantized RKNN.')
    return ap.parse_args()


def main():
    args = parse_args()
    rknn = RKNN()
    if args.pc_sim:
        # PC 模拟：用 ONNX 直接 build，target=None
        rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=args.target,
        )
        assert rknn.load_onnx(model=args.onnx)==0
        assert rknn.build(do_quantization=False)==0
        assert rknn.init_runtime()==0
    else:
        assert rknn.load_rknn(args.model)==0
        # load_rknn 模式必须指定 target，否则会走 PC 模拟而报错
        assert rknn.init_runtime(target=args.target)==0
    img = cv2.imread(args.image)
    data = preprocess(img, tuple(args.img_size), use_int8=args.int8)
    t0=time.time()
    outputs = rknn.inference(inputs=[data], data_format='nchw')
    print(f'infer time: {(time.time()-t0)*1000:.2f} ms')
    dets = postprocess(outputs[0][0], img.shape, conf_thresh=args.conf)
    if dets.shape[0] == 0:
        print('No detections above threshold; saved original image.')
        cv2.imwrite('result_rknn.jpg', img)
    else:
        names = [n.strip() for n in open(args.labels)]
        for x1,y1,x2,y2,s,c in dets:
            cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,255),2)
            cv2.putText(img,f'{names[int(c)]}:{s:.2f}',(int(x1),int(y1)-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
        cv2.imwrite('result_rknn.jpg', img)
        print(f'saved result_rknn.jpg, dets={len(dets)}')

    rknn.release()

if __name__ == '__main__':
    main()
