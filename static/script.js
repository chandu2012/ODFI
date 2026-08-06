document.getElementById('uploadForm').addEventListener('submit', function(e) {
    e.preventDefault();

    const formData = new FormData(this);
    window.speechSynthesis.cancel(); // reset speech

    fetch('/detect', {
        method: 'POST',
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("resultMsg").innerText = data.result;
        document.getElementById("preview").innerHTML = `<img src="${data.image_path}" width="400">`;
        speakOnce(data.result);
    })
    .catch(err => {
        alert("Detection failed!");
        console.error(err);
    });
});

function startVoiceInput() {
    const recognition = new webkitSpeechRecognition() || new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.onresult = function(event) {
        const transcript = event.results[0][0].transcript;
        document.getElementById("query").value = transcript;
    };
    recognition.start();
}

function speakOnce(text) {
    if (!window.hasSpoken) {
        const msg = new SpeechSynthesisUtterance(text);
        window.speechSynthesis.speak(msg);
        window.hasSpoken = true;
    }
}
