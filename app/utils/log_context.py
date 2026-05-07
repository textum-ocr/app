import logging
from contextvars import ContextVar, Token

_job_id_var: ContextVar[str] = ContextVar('job_id', default='-')
_page_id_var: ContextVar[str | None] = ContextVar('page_id', default=None)


def set_job_id(job_id: str) -> Token:
    return _job_id_var.set(job_id)


def reset_job_id(token: Token) -> None:
    _job_id_var.reset(token)


def set_page_id(page_id: str) -> Token:
    return _page_id_var.set(page_id)


def reset_page_id(token: Token) -> None:
    _page_id_var.reset(token)


def _build_job_scope() -> str:
    job_id = _job_id_var.get()[:8]
    page_id = _page_id_var.get()
    if job_id == '-':
        return '-'
    if page_id:
        return f"{job_id}_page_{page_id}"
    return job_id


class JobIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.job_id = _job_id_var.get()[:8]
        record.page_id = _page_id_var.get() or '-'
        record.job_scope = _build_job_scope()
        return True
