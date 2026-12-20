import datetime, hashlib, json


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="minutes")


def write(p, value):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(p)


def digest(path):
    with path.open("rb") as f:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            hasher.update(chunk)
        return hasher.hexdigest()
