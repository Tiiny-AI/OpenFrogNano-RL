"""ASGI admission fencing for independent resident evaluation engines."""

from contextvars import ContextVar


# Actor methods access the context through this module so Ray can serialize them.
EVAL_JOB = ContextVar('molt_eval_job', default=None)


class EvalAdmissionGuard:
    def __init__(self, app, owner):
        self.app, self.owner = app, owner

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not getattr(self.owner, '_eval_guard_enabled', False):
            return await self.app(scope, receive, send)
        if scope.get('path') in ('/health', '/ping', '/metrics'):
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        version = headers.get(b'x-molt-eval-job', b'').decode()
        if not version or version != getattr(self.owner, '_eval_job', None):
            await send({'type': 'http.response.start', 'status': 409,
                        'headers': [(b'content-type', b'application/json')]})
            return await send({'type': 'http.response.body', 'body': b'{"error":"inactive eval job"}'})
        self.owner._eval_active += 1
        try:
            return await self.app(scope, receive, send)
        finally:
            self.owner._eval_active -= 1
