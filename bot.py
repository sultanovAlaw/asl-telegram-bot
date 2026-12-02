import os
import io
import asyncio
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from aiogram.filters import CommandStart

BOT_TOKEN = os.getenv("BOT_TOKEN", "BOT_TOKENINGIZDI_USI_JERGE_QOYIN")

# 1. 128x128 CNN Model arxitekturası
class SimpleCNN128(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# 2. Saqlanǵan modeldi júklew
checkpoint = torch.load("asl_cnn_model.pt", map_location="cpu", weights_only=True)
CLASSES = checkpoint["classes"]

model = SimpleCNN128(len(CLASSES))
model.load_state_dict(checkpoint["model_state"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def predict_sign(image: Image.Image):
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor)[0], dim=0)
        idx = probs.argmax().item()
    return CLASSES[idx], round(probs[idx].item() * 100, 2)

# 3. Telegram Bot
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

@dp.message(CommandStart())
async def start_cmd(message: Message):
    await message.answer(
        f"Sálem! 👋 Maǵan ASL alifbosınıń 5 statik ishorası (<b>{', '.join(CLASSES)}</b>) súwretin jiberiń.",
        parse_mode="HTML"
    )

@dp.message(F.photo)
async def handle_photo(message: Message):
    photo = message.photo[-1]
    file_info = await bot.get_file(photo.file_id)
    downloaded = await bot.download_file(file_info.file_path)

    img = Image.open(io.BytesIO(downloaded.read())).convert("RGB")
    sign, conf = predict_sign(img)

    await message.reply(
        f"🤟 Anıqlanǵan ishora: <b>{sign}</b>\n"
        f"📊 Isenim dárejesi: <b>{conf}%</b>",
        parse_mode="HTML"
    )

# 4. Render Web Server
async def health_check(request):
    return web.Response(text="ASL Bot is running!")

async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", 10000))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()

async def main():
    await start_web_server()
    print("ASL 128x128 CNN Bot iske tústi...")
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())