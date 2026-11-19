"""Compare per-frame outputs with a baseline; agreement is not labelled accuracy."""
import argparse
import json
import math
from pathlib import Path
import statistics

def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);w=max(0,min(a[0]+a[2],b[0]+b[2])-x);h=max(0,min(a[1]+a[3],b[1]+b[3])-y)
    inter=w*h
    return inter/max(1,a[2]*a[3]+b[2]*b[3]-inter)

def compare(reference,actual):
    if len(reference) != len(actual):
        raise ValueError("Different frame counts")
    result={'frames':len(reference),'count_difference_frames':0,'unmatched_baseline_targets':0,
            'unmatched_candidate_targets':0,'matched_targets':0,'belt_comparisons':0,'belt_differences':0,
            'danger_comparisons':0,'danger_differences':0,'keypoint_visibility_differences':0,'keypoint_slots':0}
    distances=[];overlaps=[];worst=[]
    for ref,act in zip(reference,actual):
        if ref['frame'] != act['frame']:
            raise ValueError("Mismatched frame indices")
        result['count_difference_frames']+=len(ref['persons'])!=len(act['persons'])
        remaining=set(range(len(act['persons'])))
        frame_distances=[]
        for p in ref['persons']:
            pairs=[(iou(p['bbox'],act['persons'][j]['bbox']),j) for j in remaining if p['class']==act['persons'][j]['class'] and p['seat']==act['persons'][j]['seat']]
            score,j=max(pairs,default=(0,-1))
            if score<.5:result['unmatched_baseline_targets']+=1;continue
            remaining.remove(j);q=act['persons'][j];overlaps.append(score);result['matched_targets']+=1
            if p['keypoints'] and q['keypoints']:
                result['belt_comparisons']+=1;result['belt_differences']+=p['belt']!=q['belt']
                result['danger_comparisons']+=1;result['danger_differences']+=(p['foot'],p['head'])!=(q['foot'],q['head'])
                for x,y in zip(p['keypoints'],q['keypoints']):
                    result['keypoint_slots']+=1
                    result['keypoint_visibility_differences']+=(x is None)!=(y is None)
                    if x is not None and y is not None:frame_distances.append(math.dist(x,y))
        result['unmatched_candidate_targets']+=len(remaining)
        if frame_distances:
            distances.extend(frame_distances);worst.append((max(frame_distances),ref['frame']))
    result.update(mean_bbox_iou=statistics.mean(overlaps) if overlaps else None,
                  mean_keypoint_delta_image_px=statistics.mean(distances) if distances else None,
                  p95_keypoint_delta_image_px=sorted(distances)[int(.95*len(distances))] if distances else None,
                  worst_frames=sorted(worst,reverse=True)[:8],
                  note='baseline agreement only; unmatched targets are not ground-truth misses')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    read=lambda folder:[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
    reference=read(a.folder/'baseline-r1');report={}
    for folder in sorted(a.folder.iterdir()):
        if folder.is_dir() and (folder/'trace.jsonl').exists():report[folder.name]=compare(reference,read(folder))
    (a.folder/'agreement.json').write_text(json.dumps(report,indent=2))
    for k,v in report.items():
        if k.endswith('-r1'):print(k,json.dumps(v))

if __name__=='__main__':main()
