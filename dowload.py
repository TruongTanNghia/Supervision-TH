from supervision.assets import download_assets, VideoAssets

# Tải video đường cao tốc để dùng xuyên suốt giáo trình
download_assets(VideoAssets.VEHICLES)
print(VideoAssets.VEHICLES.value)  # "vehicles.mp4"
