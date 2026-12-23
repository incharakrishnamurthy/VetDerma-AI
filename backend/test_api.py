import requests


url = "http://127.0.0.1:5000/predict"

image_path = r"C:\Users\ASUS\Downloads\AI-Animal-Skin-Disease-Detection-main\AI-Animal-Skin-Disease-Detection-main\training\dataset\cow\test\foot-and-mouth\-15-_jpg.rf.7bd97d4dd140f2fd0149627463ee132b.jpg"


with open(image_path, "rb") as image:

    files = {
        "image": image
    }

    data = {
        "animal": "cow"
    }

    response = requests.post(
        url,
        files=files,
        data=data
    )


print("Status:", response.status_code)

print("Response:", response.json())