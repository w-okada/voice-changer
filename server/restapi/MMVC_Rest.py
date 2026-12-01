from __future__ import annotations
import os
import sys

from restapi.mods.trustedorigin import SecurityHeadersMiddleware, TrustedOriginMiddleware
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mods.origins import compute_local_origins, normalize_origins
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from typing import Callable, Optional, Sequence, Literal
from mods.log_control import VoiceChangaerLogger
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from voice_changer.VoiceChangerManager import VoiceChangerManager

from restapi.MMVC_Rest_Hello import MMVC_Rest_Hello
from restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger
from restapi.MMVC_Rest_Fileuploader import MMVC_Rest_Fileuploader
from restapi.MMVC_Rest_LocalModels import MMVC_Rest_LocalModels
from restapi.MMVC_Rest_FishSpeech import MMVC_Rest_FishSpeech
from const import MODEL_DIR_STATIC, UPLOAD_DIR, getFrontendPath, getStudioPath, TMP_DIR
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams

logger = VoiceChangaerLogger.get_instance().getLogger()


class ValidationErrorLoggingRoute(APIRoute):
    def get_route_handler(self) -> Callable:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            try:
                return await original_route_handler(request)
            except RequestValidationError as exc:  # type: ignore
                print("Exception", request.url, str(exc))
                from fastapi.encoders import jsonable_encoder
                try:
                    body = await request.body()
                    body_text = body[:1024].decode("utf-8", errors="replace")
                except RuntimeError:
                    exc_body = getattr(exc, "body", None)
                    body_text = str(exc_body)[:1024] if exc_body is not None else ""
                detail = {
                    "errors": jsonable_encoder(
                        exc.errors(),
                        custom_encoder={bytes: lambda value: value[:1024].decode("utf-8", errors="replace")},
                    ),
                    "body": body_text,
                }
                raise HTTPException(status_code=422, detail=detail)

        return custom_route_handler


class MMVC_Rest:
    _instance = None

    @classmethod
    def get_instance(
        cls,
        voiceChangerManager: VoiceChangerManager,
        voiceChangerParams: VoiceChangerParams,
        allowedOrigins: Optional[Sequence[str]] = None,
        port: Optional[int] = None,
        access_token: str | None = None,
    ):
        if cls._instance is None:
            logger.info("[Voice Changer] MMVC_Rest initializing...")
            app_fastapi = FastAPI()
            app_fastapi.router.route_class = ValidationErrorLoggingRoute
            app_fastapi.add_middleware(
                TrustedOriginMiddleware,
                allowed_origins=allowedOrigins,
                port=port,
                access_token=access_token,
            )
            origins = set(compute_local_origins(port))
            if allowedOrigins:
                origins.update(normalize_origins(allowedOrigins))
            app_fastapi.add_middleware(
                CORSMiddleware,
                allow_origins=sorted(origins),
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )
            app_fastapi.add_middleware(
                SecurityHeadersMiddleware,
                allowed_origins=allowedOrigins,
                port=port,
            )

            for directory in (UPLOAD_DIR, TMP_DIR, voiceChangerParams.model_dir):
                os.makedirs(directory, exist_ok=True)
            app_fastapi.mount(
                "/front",
                StaticFiles(directory=f"{getFrontendPath()}", html=True),
                name="static",
            )

            app_fastapi.mount(
                "/trainer",
                StaticFiles(directory=f"{getFrontendPath()}", html=True),
                name="static",
            )

            app_fastapi.mount(
                "/recorder",
                StaticFiles(directory=f"{getFrontendPath()}", html=True),
                name="static",
            )
            app_fastapi.mount("/tmp", StaticFiles(directory=f"{TMP_DIR}"), name="static")
            # Intentionally do NOT mount UPLOAD_DIR statically over HTTP: arbitrary uploaded
            # files (e.g. .html/.svg) would otherwise execute same-origin in the UI.
            try:
                app_fastapi.mount("/model_dir_static", StaticFiles(directory=f"{MODEL_DIR_STATIC}"), name="static")
            except Exception as e:
                print("Locating model_dir_static failed", e)

            if sys.platform.startswith("darwin") and hasattr(sys, "_MEIPASS"):
                p1 = os.path.dirname(sys._MEIPASS)
                p2 = os.path.dirname(p1)
                p3 = os.path.dirname(p2)
                model_dir = os.path.join(p3, voiceChangerParams.model_dir)
                print("mac model_dir:", model_dir)
                app_fastapi.mount(
                    f"/{voiceChangerParams.model_dir}",
                    StaticFiles(directory=model_dir),
                    name="static",
                )
            else:
                app_fastapi.mount(
                    f"/{voiceChangerParams.model_dir}",
                    StaticFiles(directory=voiceChangerParams.model_dir),
                    name="static",
                )

            restHello = MMVC_Rest_Hello(voiceChangerManager)
            app_fastapi.include_router(restHello.router)
            restVoiceChanger = MMVC_Rest_VoiceChanger(voiceChangerManager)
            app_fastapi.include_router(restVoiceChanger.router)
            fileUploader = MMVC_Rest_Fileuploader(voiceChangerManager)
            app_fastapi.include_router(fileUploader.router)
            localModels = MMVC_Rest_LocalModels()
            app_fastapi.include_router(localModels.router)
            fishSpeech = MMVC_Rest_FishSpeech()
            app_fastapi.include_router(fishSpeech.router)

            studio_path = getStudioPath()
            if os.path.isdir(studio_path) and os.path.isfile(os.path.join(studio_path, "index.html")):
                app_fastapi.mount(
                    "/studio",
                    StaticFiles(directory=studio_path, html=True),
                    name="kagevox_studio",
                )

            app_fastapi.mount(
                "/",
                StaticFiles(directory=f"{getFrontendPath()}", html=True),
                name="root",
            )

            cls._instance = app_fastapi
            logger.info("[Voice Changer] MMVC_Rest initializing... done.")
            return cls._instance

        return cls._instance
