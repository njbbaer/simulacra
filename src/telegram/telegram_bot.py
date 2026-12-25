import logging
import os
import textwrap
import tomllib

import aiofiles
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters
from telegram.request import HTTPXRequest

from ..cost_tracker import CostTracker
from ..simulacrum import Simulacrum
from ..telemetry import Telemetry
from ..turn_stats import format_stats
from ..utilities import PROJECT_ROOT, extract_url_content
from .message_handler import message_handler, requires_body
from .telegram_context import TelegramContext

logger = logging.getLogger("telegram_bot")
logging.basicConfig(level=logging.ERROR)

PYPROJECT_PATH = os.path.join(PROJECT_ROOT, "pyproject.toml")


class TelegramBot:
    def __init__(
        self,
        context_filepath: str,
        telegram_token: str,
        authorized_user: str,
        telemetry: Telemetry | None = None,
    ) -> None:
        self._token = telegram_token
        bot_api = os.environ.get("TELEGRAM_BOT_API")
        request = HTTPXRequest(
            connect_timeout=30.0,
            read_timeout=30.0,
            write_timeout=30.0,
        )
        builder = (
            ApplicationBuilder()
            .token(telegram_token)
            .request(request)
            .concurrent_updates(True)
        )
        if bot_api:
            builder = builder.base_url(f"{bot_api}/bot").local_mode(True)
        self.app = builder.build()
        self.sim = Simulacrum(context_filepath, telemetry=telemetry)
        self.cost_tracker = CostTracker()

        self._register_handlers(authorized_user)

    def run(self) -> None:
        self.app.run_polling(drop_pending_updates=True)

    @message_handler
    async def chat_message_handler(self, ctx: TelegramContext) -> None:
        image = await ctx.save_image_locally(self.sim.context.images_dir)
        document = await ctx.get_document_content()
        text = ctx.get_text()
        if voice := await ctx.get_voice():
            text = await self.sim.transcribe(voice)
            await ctx.send_message(f"`🎙️ {text}`")
        text, url_content = await extract_url_content(text)
        documents = [d for d in [document, url_content] if d]
        await self._chat(ctx, text, image, documents=documents)

    def _register_handlers(self, authorized_user: str) -> None:
        self.app.add_handler(
            MessageHandler(
                ~filters.User(username=[authorized_user]),  # type: ignore
                self._unauthorized,  # type: ignore
            )
        )

        command_map = [
            (["new", "n"], self._new_conversation),
            (["compact", "com"], self._compact_conversation),
            (["retry", "r"], self._retry),
            (["undoretry", "ur"], self._undo_retry),
            (["feedback", "f"], self._feedback),
            (["continue", "co"], self._continue),
            (["undo", "u"], self._undo),
            (["cancel", "x"], self._cancel),
            (["last", "l"], self._last),
            (["set"], self._set_var),
            (["preset", "p"], self._apply_preset),
            (["instruct", "i"], self._apply_freeform_instruction),
            (["stats", "s"], self._stats),
            (["clear"], self._clear),
            (["scene", "sc"], self._scene),
            (["btw", "b"], self._btw),
            (["syncbook", "sb"], self._sync_book),
            (["version", "v"], self._version),
            (["help", "h"], self._help),
            (["switch", "sw"], self._switch_conversation),
            (["name", "nm"], self._name_conversation),
            (["model", "m"], self._model),
            (["parrot"], self._parrot),
            (["start"], self._do_nothing),
        ]
        for commands, handler in command_map:
            for cmd in commands:
                self.app.add_handler(CommandHandler(cmd, handler))  # type: ignore

        self.app.add_handler(
            MessageHandler(
                filters.Regex(r"^/"),
                self._unknown_message,  # type: ignore
            )
        )

        self.app.add_handler(
            MessageHandler(
                (filters.TEXT & ~filters.COMMAND)
                | filters.PHOTO
                | filters.VOICE
                | filters.ATTACHMENT,
                self.chat_message_handler,  # type: ignore
            )
        )

        self.app.add_handler(
            MessageHandler(filters.ALL, self._unknown_message)  # type: ignore
        )
        self.app.add_error_handler(self._error_handler)  # type: ignore

    @message_handler
    async def _new_conversation(self, ctx: TelegramContext) -> None:
        if self.sim.has_messages():
            await self.sim.new_conversation()
            self.cost_tracker.reset()
            model = self.sim.context.model_key
            await ctx.send_message(f"`✅ New conversation with model '{model}'`")
        else:
            await ctx.send_message("`❌ No messages in conversation`")

    @message_handler
    async def _compact_conversation(self, ctx: TelegramContext) -> None:
        if self.sim.has_messages():
            old_size, new_size = self.sim.compact_conversation()
            self.cost_tracker.reset()
            await ctx.send_message(
                f"`✅ Compacted: {old_size // 4:,} → {new_size // 4:,} tokens`"
            )
        else:
            await ctx.send_message("`❌ No messages in conversation`")

    @message_handler
    async def _retry(self, ctx: TelegramContext) -> None:
        await self._deliver(ctx, await self.sim.retry(ctx.command_body))

    @message_handler
    async def _undo_retry(self, ctx: TelegramContext) -> None:
        self.sim.undo_retry()
        await ctx.send_message("`↩️ Retry undone`")

    @message_handler
    @requires_body("/feedback <note>")
    async def _feedback(self, ctx: TelegramContext, body: str) -> None:
        self.sim.set_feedback(body)
        await ctx.send_message("`📝 Noted`")

    @message_handler
    async def _continue(self, ctx: TelegramContext) -> None:
        await self._deliver(ctx, await self.sim.continue_conversation(ctx.command_body))

    @message_handler
    async def _undo(self, ctx: TelegramContext) -> None:
        self.sim.cancel_pending_request()
        self.sim.undo()
        if body := ctx.command_body:
            await self._chat(ctx, body)
        else:
            await ctx.send_message("`🗑️ Last message undone`")

    @message_handler
    async def _cancel(self, ctx: TelegramContext) -> None:
        if self.sim.cancel_pending_request():
            await ctx.send_message("`⏹️ Request cancelled`")
        else:
            await ctx.send_message("`❌ Nothing to cancel`")

    @message_handler
    async def _last(self, ctx: TelegramContext) -> None:
        message = self.sim.load_last_message()
        if message and (text := message.display_text):
            await ctx.send_response(text)
        else:
            await ctx.send_message("`❌ No message to show`")

    @message_handler
    async def _scene(self, ctx: TelegramContext) -> None:
        if not self.sim.context.scene_prompt:
            await ctx.send_message("`❌ No scene instructions configured`")
            return
        await self._deliver(ctx, await self.sim.scene(ctx.command_body))

    @message_handler
    @requires_body("/btw <question>")
    async def _btw(self, ctx: TelegramContext, body: str) -> None:
        await ctx.send_message(f"💭 {await self.sim.btw(body)}")
        await self._warn_cost(ctx)

    @message_handler
    async def _stats(self, ctx: TelegramContext) -> None:
        self.sim.context.refresh()
        await ctx.send_message(
            format_stats(
                self.sim.last_turn,
                self.sim.context.conversation_id,
                len(self.sim.context.conversation.messages),
                self.sim.context.conversation.cost,
                self.sim.context.conversation.plan_cost,
            )
        )

    @message_handler
    async def _clear(self, ctx: TelegramContext) -> None:
        self.sim.reset_conversation()
        self.cost_tracker.reset()
        await ctx.send_message("`🗑️ Current conversation cleared`")

    @message_handler
    @requires_body("/set <key> <value>")
    async def _set_var(self, ctx: TelegramContext, body: str) -> None:
        parts = body.split(maxsplit=1)
        if len(parts) < 2:
            await ctx.send_message("`❌ Usage: /set <key> <value>`")
            return
        key, value = parts
        self.sim.set_conversation_var(key, value)
        await ctx.send_message(f"`✅ Set {key} = {value}`")

    @message_handler
    @requires_body("/preset <key> [message]")
    async def _apply_preset(self, ctx: TelegramContext, body: str) -> None:
        parts = body.split(maxsplit=1)
        key = parts[0]
        message = parts[1] if len(parts) > 1 else None
        preset_name = self.sim.apply_preset(key)
        if not preset_name:
            await ctx.send_message(f"`❌ Unknown preset: {key}`")
            return
        if message:
            await self._chat(ctx, message)
        else:
            await ctx.send_message(f"`✅ Applied preset '{preset_name}'`")

    @message_handler
    @requires_body("/instruct <text>")
    async def _apply_freeform_instruction(
        self, ctx: TelegramContext, body: str
    ) -> None:
        self.sim.apply_instruction(body)
        await ctx.send_message("`✅ Applied instructions`")

    @message_handler
    async def _help(self, ctx: TelegramContext) -> None:
        await ctx.send_message(
            textwrap.dedent(
                """
                *Actions*
                /new - Start a new conversation
                /compact - Compact conversation
                /switch <id|name> - Switch conversation
                /name <name> - Name conversation
                /model (...) - Show or switch the model
                /retry (...) - Retry the last response, optionally with feedback
                /undoretry - Undo a retry
                /feedback <note> - Leave feedback on the last response
                /undo (...) - Undo the last exchange, optionally replacing it
                /cancel - Cancel the pending response
                /last - Show the last message again
                /clear - Clear the conversation
                /scene (...) - Generate a scene narration
                /continue (...) - Request another response
                /btw <question> - Ask about the conversation without adding to it
                /set <key> <value> - Set a variable
                /preset <key> (...) - Apply a preset
                /instruct <text> - Freeform instruction
                /syncbook (...) - Sync book position
                *Information*
                /stats - Show conversation statistics
                /version - Show the version
                /help - Show this help message
                """
            )
        )

    @message_handler
    async def _sync_book(self, ctx: TelegramContext) -> None:
        query = ctx.command_body or ""
        chunk, progress = self.sim.sync_book(query)
        num_words = len(chunk.split())
        chunk_sample = " ".join(chunk.split()[-10:])
        await ctx.send_message(
            f"`_...{chunk_sample}_\n\n📖 Synced {num_words:,} words, "
            f"now {progress:.0%} through the book.`"
        )

    @message_handler
    @requires_body("/parrot <text>")
    async def _parrot(self, ctx: TelegramContext, body: str) -> None:
        await ctx.send_response(body)

    @message_handler
    @requires_body("/switch <id|name>")
    async def _switch_conversation(self, ctx: TelegramContext, body: str) -> None:
        conv_id, conv_name = self.sim.switch_conversation(body)
        self.cost_tracker.reset()
        if conv_name:
            await ctx.send_message(
                f"`✅ Switched to conversation #{conv_id} ({conv_name})`"
            )
        else:
            await ctx.send_message(f"`✅ Switched to conversation #{conv_id}`")

    @message_handler
    async def _model(self, ctx: TelegramContext) -> None:
        if key := ctx.command_body:
            self.sim.set_model(key)
            await ctx.send_message(f"`✅ Switched to model '{key}'`")
            return
        self.sim.context.refresh()
        current = self.sim.context.model_key
        if not current:
            await ctx.send_message("`❌ No models configured`")
            return
        available = ", ".join(self.sim.context.model_keys)
        await ctx.send_message(f"*Model* · {current}\n*Available* · {available}")

    @message_handler
    @requires_body("/name <name>")
    async def _name_conversation(self, ctx: TelegramContext, body: str) -> None:
        sanitized = self.sim.name_conversation(body)
        await ctx.send_message(f"`✅ Conversation named '{sanitized}'`")

    @message_handler
    async def _version(self, ctx: TelegramContext) -> None:
        async with aiofiles.open(PYPROJECT_PATH, "rb") as f:
            content = await f.read()
            pyproject = tomllib.loads(content.decode())
        await ctx.send_message(f"`📦 Version: {pyproject['project']['version']}`")

    @message_handler
    async def _unauthorized(self, ctx: TelegramContext) -> None:
        await ctx.send_message("`❌ Unauthorized`")

    @message_handler
    async def _unknown_message(self, ctx: TelegramContext) -> None:
        await ctx.send_message("`❌ Command not recognized`")

    @message_handler
    async def _error_handler(self, ctx: TelegramContext) -> None:
        logger.error(self._redact(ctx.context.error), exc_info=True)
        if ctx.update:
            try:
                error = ctx.context.error
                error_msg = str(error) or type(error).__name__
                await ctx.send_message(f"`❌ {self._redact(error_msg)}`")
            except Exception as e:
                logger.error(f"Failed to send error message: {self._redact(e)}")

    def _redact(self, text: object) -> str:
        return str(text).replace(self._token, "[REDACTED]")

    async def _do_nothing(self, *_) -> None:
        pass

    async def _chat(
        self,
        ctx: TelegramContext,
        user_message: str | None,
        image: str | None = None,
        documents: list[str] | None = None,
    ) -> None:
        await self._deliver(ctx, await self.sim.chat(user_message, image, documents))

    async def _deliver(self, ctx: TelegramContext, response: str) -> None:
        """Send a generated response, unless it was superseded and came back empty."""
        if not response:
            return
        await ctx.send_response(response)
        await self._warn_cost(ctx)

    async def _warn_cost(self, ctx: TelegramContext) -> None:
        warnings = self.cost_tracker.get_cost_warnings(
            self.sim.last_message_cost, self.sim.get_conversation_cost()
        )
        if warnings:
            await ctx.send_message("\n".join(warnings))
