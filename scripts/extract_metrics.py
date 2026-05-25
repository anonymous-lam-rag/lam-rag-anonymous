#!/usr/bin/env python3
import os
import re
import argparse
from pathlib import Path
from datetime import datetime, timedelta

def extract_metrics_from_out(out_file):
    with open(out_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    job_id_match = re.search(r'job_id=(\d+)', content)
    
    em_match = re.search(r'\[EM\]\s*(?:\d+/\d+\s*=\s*)?([\d.]+)%', content)
    precision_match = re.search(r'\[Precision\]\s*([\d.]+)%', content)
    recall_match = re.search(r'\[Recall\]\s*([\d.]+)%', content)
    f1_match = re.search(r'\[F1\]\s*([\d.]+)%', content)
    
    if not all([job_id_match, em_match, precision_match, recall_match, f1_match]):
        return None
    
    return {
        'jobid': job_id_match.group(1),
        'em': em_match.group(1),
        'precision': precision_match.group(1),
        'recall': recall_match.group(1),
        'f1': f1_match.group(1)
    }

def check_job_status(out_file):
    with open(out_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    job_id_match = re.search(r'job_id=(\d+)', content)
    if not job_id_match:
        return None, 'Invalid file format'
    
    job_id = job_id_match.group(1)
    
    em_match = re.search(r'\[EM\]\s*(?:\d+/\d+\s*=\s*)?([\d.]+)%', content)
    precision_match = re.search(r'\[Precision\]\s*([\d.]+)%', content)
    recall_match = re.search(r'\[Recall\]\s*([\d.]+)%', content)
    f1_match = re.search(r'\[F1\]\s*([\d.]+)%', content)
    
    if all([em_match, precision_match, recall_match, f1_match]):
        return 'completed', None
    
    if re.search(r'JobState=FAILED|FAILED|Error|Exception|Traceback', content, re.IGNORECASE):
        error_lines = []
        for line in content.split('\n'):
            if re.search(r'Error|Exception|Traceback|FAILED', line, re.IGNORECASE):
                error_lines.append(line.strip())
        if error_lines:
            return 'error', error_lines[-1][:200]
        return 'error', 'Job failed'
    
    if re.search(r'JobState=RUNNING', content) or re.search(r'RUNNING', content):
        return 'running', None
    
    file_mtime = datetime.fromtimestamp(out_file.stat().st_mtime)
    time_diff = datetime.now() - file_mtime
    
    if time_diff < timedelta(minutes=5):
        return 'running', 'Recently updated'
    
    return 'unknown', 'Status unclear'

def extract_by_jobids(job_ids, log_dir=None):
    if log_dir is None:
        log_dir = Path(__file__).parent / 'logs'
    else:
        log_dir = Path(log_dir)
    
    out_files = list(log_dir.glob('*.out'))
    
    for job_id in job_ids:
        matching_files = [f for f in out_files if f'-{job_id}.out' in f.name]
        
        if not matching_files:
            print(f"jobid {job_id}")
            print("Status: File not found")
            print()
            continue
        
        out_file = matching_files[0]
        metrics = extract_metrics_from_out(out_file)
        
        if metrics:
            print(f"jobid {job_id}")
            print(f"[EM] {metrics['em']}%")
            print(f"[Precision] {metrics['precision']}%")
            print(f"[Recall] {metrics['recall']}%")
            print(f"[F1] {metrics['f1']}%")
        else:
            status, reason = check_job_status(out_file)
            print(f"jobid {job_id}")
            print(f"Status: {status}")
            if reason:
                print(f"Reason: {reason}")
        print()

def main(count=None, job_ids=None, log_dir=None):
    if job_ids:
        extract_by_jobids(job_ids, log_dir)
    else:
        if log_dir is None:
            log_dir = Path(__file__).parent / 'logs'
        else:
            log_dir = Path(log_dir)
        
        out_files = sorted(log_dir.glob('*.out'), key=lambda x: x.stat().st_mtime, reverse=True)
        
        results = []
        for out_file in out_files:
            metrics = extract_metrics_from_out(out_file)
            if metrics:
                results.append(metrics)
                if len(results) >= count:
                    break
        
        for result in results:
            print(f"jobid {result['jobid']}")
            print(f"[EM] {result['em']}%")
            print(f"[Precision] {result['precision']}%")
            print(f"[Recall] {result['recall']}%")
            print(f"[F1] {result['f1']}%")
            print()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract metrics from .out files')
    parser.add_argument('--count', type=int, default=10, help='Number of recent results to extract (default: 10)')
    parser.add_argument('--log-dir', type=str, default=None, help='Directory containing .out files (default: ./logs)')
    parser.add_argument('jobids', nargs='*', type=str, help='Space-separated job IDs to extract (e.g., 2707 2713 2705)')
    args = parser.parse_args()
    
    if args.jobids:
        main(job_ids=args.jobids, log_dir=args.log_dir)
    else:
        main(count=args.count, log_dir=args.log_dir)
