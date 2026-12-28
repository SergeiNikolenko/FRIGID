import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_spectrum_workers(worker, indices_per_gpu, *args):
    assignments = [
        (gpu, indices) for gpu, indices in enumerate(indices_per_gpu) if indices
    ]
    if not assignments:
        return []

    results = []
    with ProcessPoolExecutor(
        max_workers=len(assignments), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = {
            pool.submit(worker, gpu, indices, *args): gpu
            for gpu, indices in assignments
        }
        for job in as_completed(jobs):
            batch = job.result()
            results.extend(batch)
            print(f"GPU {jobs[job]} completed with {len(batch)} results")

    results.sort(key=lambda row: row["original_idx"])
    for row in results:
        del row["original_idx"]
    return results
