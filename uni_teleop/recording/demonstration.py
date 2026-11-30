"""Explicit demonstration boundaries, independent of teleoperation and resets."""


class DemonstrationCapture:
    def __init__(self, archive):
        self.archive = archive
        self.recording = False
        self.recording_id = 0
        self.status = 'READY - F6 to record; practice is not collected'

    def start(self):
        if self.recording:
            return
        self.recording = True
        self.status = 'RECORDING - F7 to save; Space only pauses teleoperation'

    def append(self, state, metadata):
        if self.recording:
            self.archive.append(state, dict(metadata, recording_id=self.recording_id))

    def stop(self, state, metadata):
        if not self.recording:
            return
        previous = len(self.archive.episodes)
        self.archive.append(state, dict(metadata, recording_id=self.recording_id, action=None))
        self.recording = False
        if len(self.archive.episodes) > previous:
            self.status = f'SAVED {self.recording_id:06d} - F6 for a new recording'
            self.recording_id += 1
        else:
            self.status = 'EMPTY - no robot actions collected; F6 to record'

    def discard(self):
        """Drop the current clip and leave the archive episode list unchanged."""
        discarded = self.archive.discard()
        self.recording = False
        self.status = 'DISCARDED - F6 to record'
        return discarded
