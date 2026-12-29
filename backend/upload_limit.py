from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class MultipartBodyLimit:
    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if headers.get("content-type", "").partition(";")[0].strip().lower() != "multipart/form-data":
            return await self.app(scope, receive, send)

        detail = "Multipart upload exceeds the local size limit"
        lengths = headers.getlist("content-length")
        if lengths:
            try:
                if len(lengths) != 1 or not lengths[0].isdecimal():
                    raise ValueError
                declared = int(lengths[0])
            except ValueError:
                return await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
            if declared > self.max_bytes:
                return await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise MultiPartException(detail)
            return message

        async def send_response(message: Message) -> None:
            if message["type"] == "http.response.start" and received > self.max_bytes:
                message = {**message, "status": 413}
            await send(message)

        await self.app(scope, limited_receive, send_response)
