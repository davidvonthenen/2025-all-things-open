#!/usr/bin/env python3
import warnings
import os
import threading
import requests
import time
import unicodedata
from typing import Optional

from deepgram.utils import verboselogs  # noqa: F401 (kept if you toggle verbose logs)
from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
    Microphone,
    SpeakWSOptions,
)

from openai import OpenAI

# Disable future warnings
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

# constants (unused color codes kept for optional local styling)
BOLD = "\033[1m"
RESET = "\033[0m"
MAGENTA = "\033[35m"


# ---------------------------
# Text Sanitation Utilities
# ---------------------------
SMART_REPLACEMENTS = str.maketrans({
    "\u2018": "'",   # left single quotation mark
    "\u2019": "'",   # right single quotation mark
    "\u201C": '"',   # left double quotation mark
    "\u201D": '"',   # right double quotation mark
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u2212": "-",   # minus sign
    "\u00A0": " ",   # non-breaking space
    "\u2026": "...", # ellipsis
    "\u200B": "",    # zero-width space
})


def sanitize_text(text: Optional[str]) -> str:
    """
    Normalize output text for sinks that may encode with latin-1 (e.g., some TTS/console paths).
    - Replace smart punctuation with ASCII equivalents.
    - Normalize width/compatibility forms.
    - Drop remaining non-ASCII codepoints (emojis, odd symbols) so printing/tts won't raise.
    """
    if not text:
        return ""
    # First normalize Unicode forms (e.g., full-width variants)
    text = unicodedata.normalize("NFKC", text)
    # Replace common smart punctuation
    text = text.translate(SMART_REPLACEMENTS)
    # Strip other control chars except \n and \t
    filtered = []
    for ch in text:
        o = ord(ch)
        if ch in ("\n", "\t"):
            filtered.append(ch)
        elif 32 <= o < 127:  # keep ASCII printable
            filtered.append(ch)
        # else: drop (prevents latin-1 encode errors)
    return "".join(filtered)


def log(msg: str) -> None:
    print(sanitize_text(msg))


def tts_send_chunk(conn, text: str) -> None:
    """
    Send a chunk of text to Deepgram TTS after sanitizing to ASCII-safe characters.
    """
    safe = sanitize_text(text)
    if safe:
        conn.send_text(safe)


# ---------------------------
# External helpers
# ---------------------------
def get_entities(sentence):
    url = "http://localhost:4000/entity"
    data = {
        "sentence": sentence,
    }
    response = requests.post(url, json=data)
    return response.json()


def get_question(sentence):
    url = "http://localhost:3000/question"
    data = {
        "sentence": sentence,
    }
    response = requests.post(url, json=data)
    return response.json()


def get_insights(client: OpenAI, entity, type):
    """
    Non-streaming completion using OpenAI v2.1.0.
    """
    try:
        completion = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Your name is Elizabeth. You are a helpful assistant. "
                        "Always limit your responses to using bullet points of the top 3 facts about a subject, "
                        "but limit the response to 100 words or less. "
                        "Do not use any abbreviations for anything."
                    ),
                },
                {
                    "role": "user",
                    "content": f"What is {entity} (named entity type: {type})?",
                },
            ],
        )
        return completion.choices[0].message.content
    except Exception as e:
        log(f"LLM Exception (insights): {e}")
        return ""


def main():
    try:
        # Will read OPENAI_API_KEY from env if not provided explicitly.
        openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

        openai_messages = [
            {
                "role": "system",
                "content": (
                    "Your name is Elizabeth. You are a helpful assistant. "
                    "Always limit your responses to 75 words. "
                    "Do not go over 75 words. Never say your own name."
                ),
            }
        ]

        # example of setting up a client config
        config = DeepgramClientOptions(
            options={"keepalive": "true", "speaker_playback": "true"},
            # verbose=verboselogs.DEBUG,
        )
        # If you rely on DG_API_KEY from env, pass empty string; SDK will pick it up.
        deepgram: DeepgramClient = DeepgramClient("", config)

        # create the Microphone
        microphone = Microphone()

        # listen/speak websocket connections
        dg_listen_connection = deepgram.listen.websocket.v("1")
        dg_speak_connection = deepgram.speak.websocket.v("1")

        # on_message
        def on_message(self, result, **kwargs):
            # Speech-to-Text
            sentence = result.channel.alternatives[0].transcript
            if len(sentence) < 8:
                return
            if result.is_final is False:
                return

            # sentence
            log(f"Speech-to-Text: {sentence}\n")

            if not get_question(sentence)["is_question"]:
                # get entities
                entities_json = get_entities(sentence)

                # get insights
                detected_entities = [(e["text"], e["type"]) for e in entities_json.get("spans", [])]
                for entity in detected_entities:
                    entity_name, entity_type = entity
                    log(f"Entity Discovered {entity_name} = {entity_type}")
                    insight = get_insights(openai_client, entity_name, entity_type)
                    # Print insight safely (avoid latin-1 encode errors)
                    log(f"{insight}\n")
                return
            else:
                log("Question DETECTED\n")

            # signal to continue displaying insights
            display_event = threading.Event()

            # insights
            user_insights = {}
            llm_insights = {}

            # User discovery thread
            def process_user(sentence):
                # get entities
                entities_json = get_entities(sentence)

                # get insights
                detected_entities = [(e["text"], e["type"]) for e in entities_json.get("spans", [])]
                for entity in detected_entities:
                    entity_name, entity_type = entity
                    if entity_type == "MISC":
                        continue
                    insight = get_insights(openai_client, entity_name, entity_type)
                    user_insights[entity_name + "/" + entity_type] = insight

            # LLM thread
            def process_llm(sentence):
                # append to the openai messages
                openai_messages.append({"role": "user", "content": f"{sentence}"})

                # mute the microphone to prevent feedback
                microphone.mute()

                # send to ChatGPT
                raw_response_accum = ""   # full fidelity for entity extraction & history
                tts_response_accum = ""   # sanitized for console/TTS

                try:
                    stream = openai_client.chat.completions.create(
                        model="gpt-5-mini",
                        messages=openai_messages,
                        stream=True,
                    )

                    # OpenAI v2.1.0 streaming: iterate chunks; use delta.content
                    for chunk in stream:
                        if not chunk or not getattr(chunk, "choices", None):
                            continue
                        delta = chunk.choices[0].delta
                        if delta is None:
                            continue
                        llm_output = getattr(delta, "content", None)
                        if not llm_output:
                            continue

                        # accumulate
                        raw_response_accum += llm_output

                        # sanitize per-chunk for TTS, so we never push unsupported codepoints
                        safe_chunk = sanitize_text(llm_output)
                        if safe_chunk:
                            tts_response_accum += safe_chunk
                            tts_send_chunk(dg_speak_connection, safe_chunk)

                    # Log and store assistant turn
                    log(f"Text-to-Speech: {tts_response_accum}\n")
                    openai_messages.append(
                        {"role": "assistant", "content": f"{raw_response_accum}"}
                    )
                    dg_speak_connection.flush()

                    # Entity extraction runs on the raw (unsanitized) response
                    entities_json = get_entities(raw_response_accum)

                    # get insights (filter types that you want to skip)
                    detected_entities = [(e["text"], e["type"]) for e in entities_json.get("spans", [])]
                    for entity in detected_entities:
                        entity_name, entity_type = entity
                        if entity_type in {"MISC", "BRANDS", "EVENT", "DATE"}:
                            continue
                        insight = get_insights(openai_client, entity_name, entity_type)
                        llm_insights[entity_name + "/" + entity_type] = insight

                    # signal to continue displaying insights
                    display_event.set()

                except Exception as e:
                    # Any encode/print/tts errors land here; logged safely
                    log(f"LLM Exception: {e}")

            # Start a new thread for processing user
            user_thread = threading.Thread(target=process_user, args=(sentence,), daemon=True)
            user_thread.start()

            # Start a new thread for processing LLM
            llm_thread = threading.Thread(target=process_llm, args=(sentence,), daemon=True)
            llm_thread.start()

            # wait for print insights
            while True:
                time.sleep(0.5)
                if display_event.is_set():
                    total_insights = {**user_insights, **llm_insights}
                    for entity_name_type, insight in total_insights.items():
                        entity_name, entity_type = entity_name_type.split("/")
                        log(f"Entity Discovered {entity_name} = {entity_type}")
                        log(f"Insight:\n{sanitize_text(insight)}\n")
                    break

            # join threads
            user_thread.join()
            llm_thread.join()

            # wait for audio completion
            dg_speak_connection.wait_for_complete()

            # unmute the microphone
            microphone.unmute()

        # def on_error(self, error, **kwargs):
        #     log(f"\n\n{error}\n\n")

        dg_listen_connection.on(LiveTranscriptionEvents.Transcript, on_message)
        # dg_listen_connection.on(LiveTranscriptionEvents.Error, on_error)

        # start speak connection
        speak_options: SpeakWSOptions = SpeakWSOptions(
            model="aura-luna-en",
            encoding="linear16",
            sample_rate=16000,
        )
        if not dg_speak_connection.start(speak_options):
            log("Failed to start speak connection")
            return

        # start listen connection
        listen_options: LiveOptions = LiveOptions(
            model="nova-2-conversationalai",
            smart_format=True,
            language="en-US",
            encoding="linear16",
            channels=1,
            sample_rate=16000,
        )
        if not dg_listen_connection.start(listen_options):
            log("Failed to start listen connection")
            return

        # set the callback on the microphone object
        microphone.set_callback(dg_listen_connection.send)

        # start microphone
        microphone.start()

        # wait until finished
        input("\n\n\nPress Enter to stop recording...\n\n")

        # Wait for the microphone to close
        microphone.finish()

        # Indicate that we've finished
        dg_listen_connection.finish()
        dg_speak_connection.finish()

        log("Finished")

    except Exception as e:
        log(f"Exception: {e}")
        return


if __name__ == "__main__":
    main()
import warnings
import os
import threading
import requests
import time

from deepgram.utils import verboselogs
from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
    Microphone,
    SpeakWSOptions,
)

from openai import OpenAI

# Disable future warnings
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

# constants
BOLD = "\033[1m"
RESET = "\033[0m"
MAGENTA = "\033[35m"


def get_entities(sentence):
    url = "http://localhost:4000/entity"
    data = {
        "sentence": sentence,
    }
    response = requests.post(url, json=data)

    return response.json()


def get_question(sentence):
    url = "http://localhost:3000/question"
    data = {
        "sentence": sentence,
    }
    response = requests.post(url, json=data)

    return response.json()


def get_insights(client: OpenAI, entity, type):
    """
    Non-streaming completion using OpenAI v2.1.0.
    """
    try:
        completion = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Your name is Elizabeth. You are a helpful assistant. "
                        "Always limit your responses to using bullet points of the top 2 facts about a subject, "
                        "but limit the response to 75 words or less. "
                        "Do not use any abbreviations for anything."
                    ),
                },
                {
                    "role": "user",
                    "content": f"What is {entity} (named entity type: {type})?",
                },
            ],
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"LLM Exception: {e}")
        return ""


def main():
    try:
        # Will read OPENAI_API_KEY from env if not provided explicitly.
        openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

        openai_messages = [
            {
                "role": "system",
                "content": (
                    "Your name is Elizabeth. You are a helpful assistant. "
                    "Always limit your responses to 75 words. "
                    "Do not go over 75 words. Never say your own name."
                ),
            }
        ]

        # example of setting up a client config
        config = DeepgramClientOptions(
            options={"keepalive": "true", "speaker_playback": "true"},
            # verbose=verboselogs.DEBUG,
        )
        deepgram: DeepgramClient = DeepgramClient("", config)

        # create the Microphone
        microphone = Microphone()

        # listen
        dg_listen_connection = deepgram.listen.websocket.v("1")
        dg_speak_connection = deepgram.speak.websocket.v("1")

        # on_message
        def on_message(self, result, **kwargs):
            # Speech-to-Text
            sentence = result.channel.alternatives[0].transcript
            if len(sentence) < 8:
                return
            if result.is_final is False:
                return

            # sentence
            print(f"Speech-to-Text: {sentence}\n\n")

            if not get_question(sentence)["is_question"]:
                # get entities
                entities_json = get_entities(sentence)

                # get insights
                detected_entities = [(e["text"], e["type"]) for e in entities_json.get("spans", [])]
                for entity in detected_entities:
                    entity_name, entity_type = entity
                    print(f"Entity Discovered {entity_name} = {entity_type}")
                    insight = get_insights(openai_client, entity_name, entity_type)
                    print(f"{insight}\n\n")

                return
            else:
                print(f"Question DETECTED\n\n")

            # signal to continue displaying insights
            display_event = threading.Event()

            # insights
            user_insights = {}
            llm_insights = {}

            # User discovery thread
            def process_user(sentence):
                # get entities
                entities_json = get_entities(sentence)

                # get insights
                detected_entities = [(e["text"], e["type"]) for e in entities_json.get("spans", [])]
                for entity in detected_entities:
                    entity_name, entity_type = entity
                    # print(f"Entity Discovered {entity_name} = {entity_type}")
                    if entity_type == "MISC":
                        continue
                    insight = get_insights(openai_client, entity_name, entity_type)
                    user_insights[entity_name + "/" + entity_type] = insight

            # LLM thread
            def process_llm(sentence):
                # append to the openai messages
                openai_messages.append({"role": "user", "content": f"{sentence}"})

                # mute the microphone
                microphone.mute()

                # send to ChatGPT
                save_response = ""
                try:
                    stream = openai_client.chat.completions.create(
                        model="gpt-5-mini",
                        messages=openai_messages,
                        stream=True,
                    )

                    # OpenAI v2.1.0 streaming: iterate chunks; use delta.content
                    for chunk in stream:
                        if not chunk or not getattr(chunk, "choices", None):
                            continue
                        delta = chunk.choices[0].delta
                        if delta is None:
                            continue
                        llm_output = getattr(delta, "content", None)
                        if not llm_output:
                            continue

                        # accumulate and TTS
                        save_response += llm_output
                        dg_speak_connection.send_text(llm_output)

                    print(f"Text-to-Speech: {save_response}\n\n")
                    openai_messages.append(
                        {"role": "assistant", "content": f"{save_response}"}
                    )
                    dg_speak_connection.flush()

                    # get entities
                    entities_json = get_entities(save_response)

                    # get insights
                    detected_entities = [(e["text"], e["type"]) for e in entities_json.get("spans", [])]
                    for entity in detected_entities:
                        entity_name, entity_type = entity
                        # print(f"Entity Discovered {entity_name} = {entity_type}")
                        if entity_type == "MISC":
                            continue
                        if entity_type == "BRANDS":
                            continue
                        if entity_type == "EVENT":
                            continue
                        if entity_type == "DATE":
                            continue
                        insight = get_insights(openai_client, entity_name, entity_type)
                        llm_insights[entity_name + "/" + entity_type] = insight

                    # signal to continue displaying insights
                    display_event.set()

                except Exception as e:
                    print(f"LLM Exception: {e}")

            # Start a new thread for processing user
            user_thread = threading.Thread(target=process_user, args=(sentence,))
            user_thread.start()

            # Start a new thread for processing LLM
            llm_thread = threading.Thread(target=process_llm, args=(sentence,))
            llm_thread.start()

            # wait for print insights
            while True:
                time.sleep(0.5)
                if display_event.is_set():
                    total_insights = {**user_insights, **llm_insights}
                    for entity_name_type, insight in total_insights.items():
                        entity_name, entity_type = entity_name_type.split("/")
                        print(f"Entity Discovered {entity_name} = {entity_type}")
                        print(f"Insight:\n{insight}\n\n")
                    break

            # join threads
            user_thread.join()
            llm_thread.join()

            # wait for audio completion
            dg_speak_connection.wait_for_complete()

            # unmute the microphone
            microphone.unmute()

        # def on_error(self, error, **kwargs):
        #     print(f"\n\n{error}\n\n")

        dg_listen_connection.on(LiveTranscriptionEvents.Transcript, on_message)
        # dg_connection.on(LiveTranscriptionEvents.Error, on_error)

        # start speak connection
        speak_options: SpeakWSOptions = SpeakWSOptions(
            model="aura-luna-en",
            encoding="linear16",
            sample_rate=16000,
        )
        if not dg_speak_connection.start(speak_options):
            print("Failed to start speak connection")
            return

        # start listen connection
        listen_options: LiveOptions = LiveOptions(
            model="nova-2-conversationalai",
            smart_format=True,
            language="en-US",
            encoding="linear16",
            channels=1,
            sample_rate=16000,
        )
        if not dg_listen_connection.start(listen_options):
            print("Failed to start listen connection")
            return

        # set the callback on the microphone object
        microphone.set_callback(dg_listen_connection.send)

        # start microphone
        microphone.start()

        # wait until finished
        input("\n\n\nPress Enter to stop recording...\n\n")

        # Wait for the microphone to close
        microphone.finish()

        # Indicate that we've finished
        dg_listen_connection.finish()
        dg_speak_connection.finish()

        print("Finished")

    except Exception as e:
        print(f"Exception: {e}")
        return


if __name__ == "__main__":
    main()
