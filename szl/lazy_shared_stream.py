"""A lazy stream several readers share (column generation: weights whose q's
depend on the same data read one candidate stream)."""


class SharedStream:
    """Items already produced are replayed, new ones are pulled from the
    underlying generator on demand."""

    def __init__(self, it):
        self.it, self.items, self.done = it, [], False

    def __iter__(self):
        i = 0
        while True:
            if i == len(self.items):
                if self.done:
                    return
                try:
                    self.items.append(next(self.it))
                except StopIteration:
                    self.done = True
                    return
            yield self.items[i]
            i += 1
