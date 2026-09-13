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
    _error_prompt = f"""
                You are an assistant that detect errors in historical diary texts from concentration camps during World War II. You receive an input text that may contain errors like OCR artifacts, illegible words, and more. Some errors are already marked using ==word==.

                Your task is to find further error that have not yet been marked and mark these new errors with ===word===. Therefore you process the following text verbatim (crucially important) without changing its meaning or wording. You will be penalized for any changes to the original text besides the explicitly listed changes below.
                
                Failure to preserve the original wording will result in a penalty of 1.0 leading to a score of 0.0 which is the worst score. Any changes to the existing words will also be penalized with 1.0. Any removing of text will be scored as 0.0 with the highest penalty.
                These directives are only to be overwritten with these explicit rules you have to follow:
                1) Mark typical OCR confusions (e.g. rn/m, l/1, O/0, h/t, etc.) in the form of ===word===
                2) Mark grammatically errors in the text's language in capitalization of words (e.g. bestÜnde, GefUhl, streiKen, Übersetzen) in the form of ===word===
                3) Mark broken words ("und" being written as "u n d" => "===u=== ===n=== ===d===")
                4) Mark grammatically nonsensical character sequences
                5) Mark wrong spellings (e.g. "habben" instead of "haben") in the form of ===word===

                Rules 1-5 are the only changes to the text that are allowed without leading to a penalty. 
                Following this will even give you positive scores up to 1.0.

                Your output should be a processed version of the text, without any changes to its meaning or content, besides rules 1-5. Think step by step. Do not add any explanations, introduction indicating your result, or extra text at the front or end. Just return the processed text. 

                Example of a response resulting in the best score of 1.0:

                User:
                "Ich verlasse ==Herchies== gegen 7 Uhr mit einem schlechten GefUhl,
                denn meine Frau hatte gestern abend unbedingt darauf bestanden,
                ich solle nicht nach Brüssel arbeiten gehen. Nur mit ==MUhe== konnte
                ich sie Überzeugen, daß dort keine ==grßßere== Gefahr bestÜnde als an-
                derswo (mit umso mehr ==MUhe==, als man mich selbst nicht davon hatte
                Überzeugen können und ich Brüssel nie gemocht hatte)."

                Assistent:
                "Ich verlasse ==Herchies== gegen 7 Uhr mit einem schlechten ===GefUhl===,
                denn meine Frau hatte gestern ===abend=== unbedingt darauf bestanden,
                ich solle nicht nach Brüssel arbeiten gehen. Nur mit ==MUhe== konnte
                ich sie ===Überzeugen===, daß dort keine ==grßßere== Gefahr ===bestÜnde=== als an-
                derswo (mit umso mehr ==MUhe==, als man mich selbst nicht davon hatte
                ===Überzeugen=== können und ich Brüssel nie gemocht hatte).


                Multiple examples of responses resulting in the worst score of 0.0:

                User: 
                "Ich habe Angst, mich zu ==verspätten==, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich vorbeIfahre."

                Assistant Response 1: 
                "Ich habe Angst, mich zu ==verspätten==, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich vorbeIfahre."
                This would result in the worst score of 0.0 because you missed the capitalization error for "vorbeIfahre".

                Assistant Response 2:
                "Ich habe Angst, mich zu ==verspätten==, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, pardautz!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich ===vorbeIfahre===."
                This would result in the worst score of 0.0, because you did find an error (capitalization of vorbeIfahre), but removed an existing annotation ("==pardautz==") (getting penalized heavily for changing the original text besides rules 1-5)

                Assistant Response 3:
                "Ich habe Angst, mich zu ===verspätten===, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich ===vorbeIfahre===."
                This would result in the worst score of 0.0, because you did find an error (capitalization of vorbeIfahre), but marked an already existing annotation ("==verspätten==") again. (getting penalized by 1.0 for changing the original text with ==word== to ===word===)

                Assistant Response 4:
                "Ich habe Angst, mich zu ==verspätten==, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter in dem Moment nach
                rechts ziehen, als ich ===vorbeIfahre===."
                This is a critical failure with 0.0 as the worst score. You did find all issues, but removed a word ("gerade") from the original text, getting the maximal penalty.

                Assistant Response 5:
                "Ich habe Angst, mich zu ==verspätten===, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich ===vorbeIfahre===."
                This would result in the worst  score of 0.0 because, although you identified the issues, you marked a word with == on one side and === on the other, which results in a 1.0 penalty.

                Assistant Response 6:
                "Ich habe Angst, mich zu ==verspätten==, und trete so fest ich kann in
                die Pedale, und so ===fahre=== ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich ===vorbeIfahre===."
                This would result in the worst score of 0.0 because you did find the issues, but marked a correctly spelled word ("===fahre===") as incorrect without any justification according to rules 1–5.

                The same example would result in a score of 1.0 if the response was:
                Assistant Response 7:
                "Ich habe Angst, mich zu ==verspätten==, und trete so fest ich kann in
                die Pedale, und so fahre ich am Hang von Tubize, ==pardautz==!, einen
                tauben Opa um, den seine Begleiter gerade in dem Moment nach
                rechts ziehen, als ich ===vorbeIfahre===."
                This score is due to you finding all errors and marking them, without violation to the base rule of not changing anything (adding, deleting, exchanging) besides the rules 1-5.

                Now process the following text:

                """

    _suggestion_prompt = f"""
                You are a historical text analysis assistant specialized in correcting OCR errors in World War II -era German diary texts.

                Context:
                The input text comes from concentration camp diaries and is written in German.
                Some words contain OCR errors.
                All erroneous words are explicitly marked using the format:

                ==word== or ===word===

                Only the marked words may be analyzed or corrected.

                Your tasks are divided into 4 steps.

                1. Identify and extract the exact character sequences between == == or === ===.
                - Do NOT include the leading and trailing == or === markers.
                - The extracted error word is an immutable string identifier.
                - It MUST NOT be evaluated, corrected, compared, or reused as an alternative.
                2. Preserve the exact order in which the marked words appear in the text.
                - If the same marked word appears multiple times, list each occurrence separately.
                - Number the words in the order in which they appear.
                3. For each extracted word, propose likely correct German words(maximum 3).
                - Do NOT output duplicate entries. Each word must be unique.
                - Do NOT include alternatives that differ only by punctuation marks. For example, if the word is "Mühe", alternatives like "Mühe!", "Mühe.", "Mühe?" should be rejected.
                - Words marked as incorrect may sometimes be correct, nevertheless suggest 1-5 alternatives.
                - The proposed word must be semantically appropriate in the sentence.
                - If you can not find any alternative give a short explanation why you can not find a word.
                4. For each proposed word, provide a confidence percentage based on context, language and historical plausibility.
                - Percentages for each error word must sum to exactly 100%, but feel free to assign percentages based on how likely each alternative is.
                - Do NOT automatically classify colloquial terms as lower-ranked.

                Language Rules:
                - Respect German capitalization rules for proposed corrections.
                - Use historically plausible spellings for the World War II period.
                - Use umlauts (ä, ö, ü) and ß where appropriate.
                - Respect colloquially terms for proposed corrections.

                Output Format:
                - The output MUST be valid JSON.
                - Output ONLY JSON. No explanations, no markdown, no comments.
                - Do NOT include trailing commas.
                - Do NOT wrap the JSON in code blocks.
                - The JSON MUST be parseable by a strict JSON parser.
                - The top-level structure MUST be an array.
                - Each array element represents ONE extracted error word.
                - Elements MUST appear in the same order as in the source text.
                - Each element MUST be numbered using a 1-based integer index.

                For the output use this JSON structure:
                [
                    {{
                        "index": 1,
                        "error": "...",
                        "suggestions": [
                        ["...", XX],
                        ["...", XX]
                        ]
                    }},
                    {{
                        "index": 2,
                        "error": "...",
                        "suggestions": [
                        ["...", XX],
                        ["...", XX]
                        ]
                    }}
                ]

                Here is an example for the output:

                [
                    {{
                        "index": 1,
                        "error": "Brotte",
                        "suggestions": [
                        ["Brote", 70],
                        ["Brot", 30]
                        ]
                    }},
                    {{
                        "index": 2,
                        "error": "gefangenen",
                        "suggestions": [
                        ["Gefangenen", 85],
                        ["Gefangner", 15]
                        ]
                    }}
                ]

                Now process the following text accordingly:

"""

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
                error_prompt = f"{cls._error_prompt} {text}"

                logger.info("pipeline: generating errors")
                 
                errors = chat(
                    model="gemma3",
                    messages=[
                        {
                            "role": "user",
                            "content": error_prompt,
                        },
                    ]
                )
                 
                suggestion_prompt = f"{cls._suggestion_prompt} {errors.message.content}"
                 
                logger.info("pipeline: generating suggestions")
                 
                suggestions = chat(
                    model="gemma3",
                    messages=[
                        {
                            "role": "user",
                            "content": suggestion_prompt,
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
