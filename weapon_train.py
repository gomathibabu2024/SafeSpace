from ultralytics import YOLO

def train_yolov8_model():
    # Load the pre-trained YOLOv8 model (small version yolov8s for better accuracy)
    model = YOLO("yolov8n.pt")  # Use the small model for better accuracy and speed

    # Train the model on your custom dataset
    model.train(
         data="./dataset/dataset.yaml",  # Path to your dataset YAML file
        epochs=20,                      # Reduce epochs to 20 for faster training
        imgsz=416,                      # Use 416px image size for faster processing
        batch=2,                        # Lower batch size to reduce memory load
        workers=2,                      # Use fewer workers
        half=True                       # Enable mixed precision (helps speed)
    )
    
    # Save the trained model
    model.save("best_model.pt")

if __name__ == "__main__":
    train_yolov8_model()