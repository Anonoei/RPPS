"""The server's folders a browser may take files from (rpps serve --files): listed, and a file of them named, never
anything outside them, and no path of the machine's told

    folders = Folders(["/data/captures"])
    folders.list(0, "lte")               # {"root": 0, "path": "lte", "dirs": [...], "files": [{"name", "size"}]}
    folders.file(0, "lte/a.sigmf-meta")  # -> its Path"""
from pathlib import Path

from . import settings

class Folders:
    def __init__(self, folders=()):
        self.folders = []
        for f in folders or ():
            path = Path(f).expanduser().resolve()
            if not path.is_dir():
                raise ValueError(f"--files {f}: no such folder")
            self.folders.append(path)

    def names(self):
        """What each folder is called by"""
        return [f.name or str(f) for f in self.folders]

    def _inside(self, root, path):
        if not isinstance(root, int) or not 0 <= root < len(self.folders):
            raise ValueError("no such folder of the server's (rpps serve --files)")
        top = self.folders[root]
        got = (top/str(path or "")).resolve()
        if not got.is_relative_to(top): # (a "..", an absolute path, or a link out of it)
            raise ValueError(f"{path}: outside the folder")
        return got

    def has(self, path):
        """Whether `path` is a file inside one of the folders"""
        got = Path(path).resolve()
        return got.is_file() and any(got.is_relative_to(top) for top in self.folders)

    def list(self, root, path=""):
        folder = self._inside(root, path)
        if not folder.is_dir():
            raise ValueError(f"{path}: no such folder")
        dirs, files = [], []
        for p in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if p.name.startswith(".") or not p.resolve().is_relative_to(self.folders[root]):
                continue
            try:
                if p.is_dir():
                    dirs.append(p.name)
                elif p.is_file() and p.suffix != ".sigmf-data": # (a recording is picked by its .sigmf-meta)
                    files.append({"name": p.name, "size": p.stat().st_size if p.suffix != ".sigmf-meta"
                                  else _size(p.with_suffix(".sigmf-data"))})
            except OSError:
                continue
        most = settings.server.LISTED
        top = self.folders[root]
        return {"root": root, "path": "" if folder == top else folder.relative_to(top).as_posix(),
                "dirs": dirs[:most], "files": files[:most], "more": max(0, len(dirs) - most) + max(0, len(files) - most)}

    def file(self, root, path):
        got = self._inside(root, path)
        if not got.is_file():
            raise ValueError(f"{path}: no such file")
        return got

def _size(path):
    return path.stat().st_size if path.is_file() else 0
