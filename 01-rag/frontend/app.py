import chainlit as cl
import requests
import os

API_URL = "http://localhost:8000"


@cl.on_chat_start
async def start():
    files = None
    while files is None:
        files = await cl.AskFileMessage(
            content="Silahkan upload file PDF Laporan untuk memulai.",
            accept=["application/pdf"],
            max_size_mb=20,
        ).send()

    file = files[0]
    msg = cl.Message(content=f"Sedang memproses `{file.name}`...")
    await msg.send()

    # Send to FastAPI Ingestion
    with open(file.path, "rb") as f:
        response = requests.post(f"{API_URL}/ingest", files={"file": f})

    if response.status_code == 200:
        msg.content = (
            f"Selesai! `{file.name}` berhasil di-ingest. Silahkan ajukan pertanyaan."
        )
        await msg.update()
    else:
        msg.content = f"Error saat memproses file: {response.text}"
        await msg.update()


@cl.on_message
async def main(message: cl.Message):
    # Send to FastAPI Query
    payload = {"question": message.content, "session_id": cl.user_session.get("id")}

    response = requests.post(f"{API_URL}/query", json=payload)

    if response.status_code == 200:
        data = response.json()
        answer = data["answer"]
        sources = data["sources"]

        # Add metadata as elements
        elements = [
            cl.Text(
                name=f"Source {i + 1}",
                content=f"Page {s['page']}: {s['content']}...",
                display="side",
            )
            for i, s in enumerate(sources)
            if s["page"]
        ]

        await cl.Message(content=answer, elements=elements).send()
    else:
        await cl.Message(content=f"Error: {response.text}").send()
