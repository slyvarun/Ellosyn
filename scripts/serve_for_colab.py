"""
Resumable HTTP Range file server (206 Partial Content) for streaming
ellosyn-esi.zip and frozen kaggle_dataset/{v2,v3_realistic} directly to Google Colab.
Read-only: never modifies kaggle_dataset/.
"""
import argparse
import functools
import http.server
import os
import re
import socketserver
import urllib.parse


ALLOWED_PREFIXES = (
    "/ellosyn-esi.zip",
    "/kaggle_dataset/v2/",
    "/kaggle_dataset/v3_realistic/",
)


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def _is_allowed(self, req_path):
        clean = urllib.parse.unquote(req_path.split("?", 1)[0])
        if ".." in clean.split("/"):
            return False
        return any(clean == p or clean.startswith(p) for p in ALLOWED_PREFIXES)

    def send_head(self):
        if not self._is_allowed(self.path):
            self.send_error(403, "Forbidden: only ellosyn-esi.zip and kaggle_dataset/{v2,v3_realistic} are served.")
            return None

        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        if not os.path.exists(path):
            self.send_error(404, "File not found")
            return None

        file_size = os.path.getsize(path)
        range_header = self.headers.get("Range")
        if range_header:
            m = re.match(r"bytes=(\d+)-(\d*)", range_header.strip())
            if not m:
                self.send_error(416, "Invalid Range header")
                return None
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else file_size - 1
            if start >= file_size or end < start:
                self.send_error(416, "Requested Range Not Satisfiable")
                return None
            end = min(end, file_size - 1)
            length = end - start + 1

            f = open(path, "rb")
            f.seek(start)
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self._range_remaining = length
            return f

        f = open(path, "rb")
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        self._range_remaining = None
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_range_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        bufsize = 1024 * 1024
        while remaining > 0:
            chunk = source.read(min(bufsize, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description="Serve dataset read-only with HTTP Range support.")
    parser.add_argument("--root", default=r"c:\projects\startup Source localization")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    handler = functools.partial(RangeHTTPRequestHandler, directory=args.root)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Serving read-only on http://127.0.0.1:{args.port} (Range-enabled)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
