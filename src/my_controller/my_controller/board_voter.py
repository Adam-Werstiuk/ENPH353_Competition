from collections import Counter


class BoardVoter:
    def __init__(self, timeout=3.5, min_readings=2):
        self.timeout = timeout              # seconds without a board before we finalize
        self.min_readings = min_readings    # ignore boards read fewer times than this
        self.readings = []
        self.last_seen = None

    def add(self, reading, t):
        """Call each time a board is in view. reading is a string, or None if unreadable."""
        self.last_seen = t
        if reading:
            self.readings.append(reading)

    def is_finished(self, t):
        """True once a board was seen and has been out of view for `timeout` seconds."""
        if self.last_seen is None:
            return False
        return (t - self.last_seen) > self.timeout

    def best(self):
        """The voted string, or None if there weren't enough readings."""
        if len(self.readings) < self.min_readings:
            return None

        # 1. Keep only readings with the most common length
        lengths = []
        for reading in self.readings:
            lengths.append(len(reading))
        best_length = Counter(lengths).most_common(1)[0][0]

        same_length = []
        for reading in self.readings:
            if len(reading) == best_length:
                same_length.append(reading)

        # 2. At each position, take the most common character
        result = ''
        for position in range(best_length):
            chars_here = []
            for reading in same_length:
                chars_here.append(reading[position])
            result += Counter(chars_here).most_common(1)[0][0]
        return result

    def reset(self):
        self.readings = []
        self.last_seen = None