import torch
import os
import glob
import argparse

def merge_embedding_files(root_dir='./embed', pattern='*_embedding.pt', out_file='type_embeddings.pt'):
    """
    Merge matching embedding files into a dataset-to-tensor dictionary.

    Args:
        root_dir: Directory containing embedding files.
        pattern: Glob pattern for input files.
        out_file: Output filename.
    """
    merged = {}
    
    pattern = os.path.join(root_dir, pattern)
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f'No files match {pattern}')
    
    for fp in files:
        basename = os.path.basename(fp)  # e.g. 'abc_embedding.pt'
        dataset = basename.split('_')[0]
        
        emb = torch.load(fp, map_location='cpu')
        merged[dataset] = emb
    
    out_file = os.path.join(root_dir, out_file)
    torch.save(merged, out_file)
    print(f'Merged {len(files)} files into {out_file}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_dir', type=str, default='./embed')
    args = parser.parse_args()

    merge_embedding_files(args.root_dir)
