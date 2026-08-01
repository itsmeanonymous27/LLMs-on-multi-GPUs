import os,sys,torch
import shutil
from huggingface_hub import scan_cache_dir

def clean_model_from_disk(model_name,project_root):
    try:
        cache_info = scan_cache_dir()
        total, used, free = shutil.disk_usage(project_root)
        
        # Define your critical low-space limit (e.g., 25 GB)
        MIN_FREE_SPACE_BYTES = 25 * 1024 * 1024 * 1024
        active_model_bytes = 0
        for repo in cache_info.repos:
            if model_name in repo.repo_id:
                active_model_bytes = repo.size_on_disk
                break
        print(f"Current available disk space: {free / (1024**3):.2f} GB")
        
        if free < MIN_FREE_SPACE_BYTES:
            print("⚠️ Disk space is dangerously low! Cleaning up cached models to make room...")
            
            
            # Loop through cached repositories to find files we can delete
            for repo in cache_info.repos:
                # Break early if a previous deletion freed up enough room
                _, _, current_free = shutil.disk_usage(project_root)
                if current_free >= MIN_FREE_SPACE_BYTES:
                    print("✅ Freed up enough space. Stopping cleanup.")
                    break
                    
                # Skip deleting the model you literally just finished profiling 
                # so you don't instantly redownload it if your loop re-references it
                if model_name in repo.repo_id:
                    continue
                    
                for revision in repo.revisions:
                    print(f"Purging cached model revision to free space: {repo.repo_id}")
                    cache_info.delete_revisions(revision.commit_hash).execute()
                    
                    # Check space again after this specific deletion
                    _, _, current_free = shutil.disk_usage(project_root)
                    if current_free >= MIN_FREE_SPACE_BYTES:
                        break
        else:
            print("Space is fine. Retaining all downloaded models in cache.")

    except Exception as e:
        print(f"Failed to check disk or manage model cache: {e}")

    print("="*60)
