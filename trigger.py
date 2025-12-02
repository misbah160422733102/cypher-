from flask import Flask, render_template_string, request
import serial

# Replace 'COM3' with your Arduino port (check in Arduino IDE -> Tools -> Port)
arduino = serial.Serial('COM4', 9600, timeout=1)

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Servo Control Panel</title>
  <style>
    body { font-family: Arial; text-align: center; margin-top: 50px; background: #f4f4f4; }
    h1 { color: #333; }
    input[type=range] { width: 80%; }
    button { padding: 10px 20px; font-size: 16px; border-radius: 8px; background: #007BFF; color: white; border: none; cursor: pointer; }
    button:hover { background: #0056b3; }
  </style>
</head>
<body>
  <h1>Servo Control (Arduino Uno)</h1>
  <form method="POST">
    <input type="range" name="angle" min="0" max="180" value="{{ angle }}" oninput="this.nextElementSibling.value=this.value">
    <output>{{ angle }}</output><br><br>
    <button type="submit">Move Servo</button>
  </form>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def control():
    angle = 90
    if request.method == "POST":
        angle = int(request.form["angle"])
        arduino.write(f"{angle}\n".encode())
    return render_template_string(HTML, angle=angle)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
