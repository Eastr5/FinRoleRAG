"""Compose the actual reader context from scoped and global rankings."""

from operator import itemgetter


def merge_channels(scoped, global_hits, *, key=itemgetter("chunk_id")):
    """Keep up to three scoped hits, then fill five unique positions globally."""
    selected, seen = [], set()
    for channel, ranking in (("A", scoped[:3]), ("B", global_hits)):
        for hit in ranking:
            identity = key(hit)
            if identity not in seen:
                seen.add(identity)
                selected.append((hit, channel))
                if len(selected) == 5:
                    return selected
    return selected
