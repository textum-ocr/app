from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from threading import Thread
from typing import Callable
from urllib.parse import parse_qs, urlencode, urlparse
import uuid
from webbrowser import open as open_browser
from ollama import chat

logger = logging.getLogger("ReviewController")


class ReviewController:
    _server = None
    _thread = None

    _host = "localhost"
    _port = 8080
    _static_path = Path(__file__).resolve().parent / "static"

    _jobs = dict()
    _jobs_callbacks = dict()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(
                *args,
                directory=ReviewController._static_path,
                **kwargs,
            )

        def do_GET(self):
            if urlparse(self.path).path != "/job":
                super().do_GET()
                return

            args = parse_qs(urlparse(self.path).query)
            id = args.get("id", [None])[0]

            job = ReviewController._jobs[id]

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()

            self.wfile.write(json.dumps(job).encode())

        def do_POST(self):
            args = parse_qs(urlparse(self.path).query)
            id = args.get("id", [None])[0]

            length = int(self.headers["Content-Length"])
            lines = json.loads(self.rfile.read(length))["lines"]

            job = ReviewController._jobs[id]

            with open(job["path"], "r+") as file:
                job_json = json.load(file)

                job_json["pages"][job["page_id"]]["lines"] = lines

                file.seek(0)
                json.dump(job_json, file, indent=2)
                file.truncate()

            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

            ReviewController._jobs_callbacks[id]()
            
            ReviewController._remove_job(id)

    @classmethod
    def _start_server(cls):
        if cls._server is not None:
            return

        logger.info(f"starting local http server on port {cls._port}")

        cls._server = ThreadingHTTPServer(
            (cls._host, cls._port),
            cls.Handler,
        )

        cls._thread = Thread(
            target=cls._server.serve_forever,
            daemon=True,
        )

        cls._thread.start()

    @classmethod
    def _stop_server(cls):
        if cls._server is None:
            return

        logger.info("stopping local http server")

        cls._server.shutdown()
        cls._server.server_close()
        cls._thread.join()

        cls._server = None
        cls._thread = None

    @classmethod
    def _add_job(cls, path: str, lines: list[str], page_id: int, suggestions: str, callback: Callable) -> str:
        id = uuid.uuid4().hex

        cls._jobs[id] = {
            "path": path,
            "lines": lines,
            "page_id": page_id,
            "suggestions": suggestions
        }

        cls._jobs_callbacks[id] = callback

        return id

    def _remove_job(cls, id: str):
        del cls._jobs[id]
        del cls._jobs_callbacks[id]

    @classmethod
    def review(cls, json_path: str, text: str, page_id: int, on_finish: Callable):
        def pipeline():            
            try:
                with open(Path(__file__).resolve().parent / "prompt_errors.txt", "r") as file:
                    _error_prompt = f"{file.read()} {text}"

                logger.info("pipeline: generating errors")
                 
                errors = chat(
                    model="gemma3:12b",
                    messages=[
                        {
                            "role": "user",
                            "content": _error_prompt,
                        },
                    ]
                )

                with open(Path(__file__).resolve().parent / "prompt_suggestions.txt", "r") as file:
                    _suggestion_prompt = f"{file.read()} {errors.message.content}"
                
                logger.info("pipeline: generating suggestions")
                 
                suggestions = chat(
                    model="gemma3:12b",
                    messages=[
                        {
                            "role": "user",
                            "content": _suggestion_prompt,
                        },
                    ]
                )
                
                cls._start_server()

                id = cls._add_job(json_path, text, page_id, suggestions.message.content, on_finish)

                logger.info("pipeline: opening browser")

                open_browser(
                    f"http://{cls._host}:{cls._port}/?id={id}"
                )
            except Exception as e:
                logger.info(f"pipeline: failed with error {e}")
            finally:
                logger.info(f"pipeline: finished")

        Thread(target=pipeline, daemon=True).start()
