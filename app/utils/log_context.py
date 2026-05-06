import logging
from contextvars import ContextVar, Token

_job_id_var: ContextVar[str] = ContextVar('job_id', default='-')


def set_job_id(job_id: str) -> Token:
    return _job_id_var.set(job_id)


def reset_job_id(token: Token) -> None:
    _job_id_var.reset(token)


class JobIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.job_id = _job_id_var.get()[:8]
        return True
