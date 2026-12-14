import asyncio
from random import randint
from PIL import Image
import os
import requests
from time import sleep
from io import BytesIO
import base64
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())
ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID")
API_TOKEN = os.getenv("CF_API_TOKEN")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GENERATED_IMAGES_DIR = os.path.join(PROJECT_ROOT, "Data", "Generated")


def open_images(prompt: str):
    prompt_clean = prompt.replace(" ", "_")
    files = [f"{prompt_clean}{i}.Jpg" for i in range(1, 5)]

    for jpg_file in files:
        image_path = os.path.join(GENERATED_IMAGES_DIR, jpg_file)
        try:
            img = Image.open(image_path)
            print(f"Opening image: {image_path}")
            img.show()
            sleep(1)
        except IOError:
            print(f"Unable to open {image_path}")


def fetch_single_image(prompt_text):
    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {"Authorization": f"Bearer {API_TOKEN}"}
    response = requests.post(url, headers=headers, json={"prompt": prompt_text}, timeout=60)
    response.raise_for_status()

    image_b64 = response.json()["result"]["image"]
    return Image.open(BytesIO(base64.b64decode(image_b64)))


async def generate_images(prompt: str):
    os.makedirs(GENERATED_IMAGES_DIR, exist_ok=True)
    tasks = []

    for _ in range(4):
        full_prompt = f"{prompt}, quality=4k, sharpness=maximum, Ultra High details, high resolution, seed = {randint(0, 1000000)}"
        task = asyncio.to_thread(fetch_single_image, full_prompt)
        tasks.append(task)

    image_results = await asyncio.gather(*tasks)

    for i, img in enumerate(image_results):
        image_path = os.path.join(GENERATED_IMAGES_DIR, f"{prompt.replace(' ', '_')}{i + 1}.Jpg")
        img.save(image_path, "JPEG")
        print(f"Saved image: {image_path}")


def GenerateImages(prompt: str):
    asyncio.run(generate_images(prompt))
    open_images(prompt)
    
    print("Image Generation Watcher Started. Waiting for triggers...")
    while True:
        try:
            data_path = os.path.join(PROJECT_ROOT, "Frontend", "Files", "ImageGeneration.data")
            if not os.path.exists(data_path):
                os.makedirs(os.path.dirname(data_path), exist_ok=True)
                with open(data_path, "w") as f:
                    f.write("False,False")
            with open(data_path, "r") as f:
                data: str = f.read().strip()
            if "," in data:
                prompt, status = data.split(",", 1)
                if status.strip() == "True":
                    print("Generating Images...")
                    GenerateImages(prompt=prompt.strip())
                    with open(data_path, "w") as f:
                        f.write("False,False")
                else:
                    sleep(1)
            else:
                sleep(1)
        except Exception as e:
            print(f"Error in watcher loop: {e}")
            sleep(1)