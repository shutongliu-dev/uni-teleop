"""Bounded, lossless state archive for deferred image rendering."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
import hashlib
from pathlib import Path
import shutil
import numpy as np


class StateArchive:
    def __init__(self, output, manifest):
        self.root = Path(output)/'replay'
        self.root.mkdir()
        manifest = dict(manifest)
        manifest['session_files_sha256'] = {name: hashlib.sha256((Path(output)/name).read_bytes()).hexdigest()
            for name in ('scene.json', 'initial_state.json') if (Path(output)/name).is_file()}
        (self.root/'manifest.json').write_text(json.dumps(manifest, indent=2))
        self.index = (self.root/'frames.jsonl').open('x', buffering=1)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='state-archive')
        self.pending = deque()
        self.count = 0

    def append(self, arrays, metadata):
        # Backpressure rather than silently dropping state/action pairs.
        while self.pending and (self.pending[0].done() or len(self.pending) >= 4):
            self.pending.popleft().result()
        name = f'{self.count:06d}.npz'
        copied = {key: np.array(value, copy=True) for key, value in arrays.items()}
        row = dict(metadata, file=name, frame=self.count)
        def write():
            temporary = self.root/(name+'.partial')
            with temporary.open('xb') as stream:
                np.savez(stream, **copied)
            temporary.rename(self.root/name)
            self.index.write(json.dumps(row, allow_nan=False)+'\n')
        self.pending.append(self.pool.submit(write))
        self.count += 1

    def close(self):
        self.pool.shutdown(wait=True)
        try:
            for job in self.pending:
                job.result()
        finally:
            self.index.close()


class EpisodeArchives:
    """Seal independent, lazily created episodes; rendering belongs to another process."""
    def __init__(self, output, manifest, settings):
        self.output = Path(output)
        self.manifest = manifest
        self.settings = settings
        self.active = None
        self.directory = None
        self.count = 0
        self.episodes = []
        self.trajectory = None

    def append(self, arrays, metadata):
        terminal = metadata.get('action') is None
        if self.active is None:
            if terminal:
                return  # Do not create empty episodes while paused or on repeated resets.
            import shutil
            self.directory = self.output/'episodes'/f'{metadata.get("recording_id", metadata["episode"]):06d}'
            self.directory.mkdir(parents=True, exist_ok=False)
            for name in ('scene.json', 'initial_state.json'):
                shutil.copy2(self.output/name, self.directory/name)
            self.active = StateArchive(self.directory, self.manifest)
            self.trajectory = None
            self._receipt('recording')
        self.active.append(arrays, metadata)
        self.count += 1
        if terminal:
            self.close()

    def _receipt(self, status):
        report = {'settings': self.settings, 'deferred_recording': {
            'status': status, 'frames': self.active.count,
            'schema': self.manifest['schema'], 'cameras': self.manifest['cameras']}}
        if self.trajectory is not None:
            report['trajectory'] = self.trajectory
        (self.directory/'session.json').write_text(json.dumps(report, indent=2))

    def close(self):
        if self.active is None:
            return
        self.active.close()
        if 'robot_control' in self.manifest:
            from .trajectory import export_trajectory
            self.trajectory = export_trajectory(self.directory)
        self._receipt('saved')
        self.episodes.append({'path': str(self.directory.relative_to(self.output)),
                              'frames': self.active.count})
        (self.output/'episodes.json').write_text(json.dumps(self.episodes, indent=2))
        self.active = None

    def discard(self):
        """Discard the active demonstration without sealing or publishing it."""
        if self.active is None:
            return False
        self.active.close()
        directory = self.directory
        self.active = None
        self.directory = None
        self.trajectory = None
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        return True
