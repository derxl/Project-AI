document.addEventListener('DOMContentLoaded', () => {
    const webcam = document.getElementById('webcam');
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    const predictionElement = document.getElementById('prediction');

    navigator.mediaDevices.getUserMedia({ video: true })
        .then(function (stream) {
            webcam.srcObject = stream;
        })
        .catch(function (error) {
            console.log("Error accessing webcam: ", error);
        });

    // capture and send to flask
    function captureAndSendImage() {
        ctx.drawImage(webcam, 0, 0, canvas.width, canvas.height);

        canvas.toBlob(function (blob) {
            const formData = new FormData();
            formData.append('image', blob, 'webcam.jpg');

            fetch('/predict', {
                method: 'POST',
                body: formData, 
            })
            .then(response => response.json())
            .then(data => {
                predictionElement.innerHTML = data.prediction;
            })
            .catch(error => {
                console.error('Error:', error);
            });
        }, 'image/jpeg'); 
    }

    webcam.addEventListener('play', function () {
        canvas.width = webcam.videoWidth;
        canvas.height = webcam.videoHeight;

        // auto capture
        setInterval(captureAndSendImage, 1800);
    });
});