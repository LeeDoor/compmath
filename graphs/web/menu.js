const buttonSound = new Audio("/sounds/button-click.mp3");
buttonSound.volume = 0.1;

for (const item of document.querySelectorAll(".tasks button, .tasks a")) {
  item.addEventListener("click", () => {
    buttonSound.currentTime = 0;
    buttonSound.play().catch(() => {
      // Воспроизведение может быть запрещено настройками браузера.
    });
  });
}
