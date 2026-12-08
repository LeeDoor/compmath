const buttonSound = new Audio("/sounds/interface-click.wav");
buttonSound.volume = 0.1;

for (const button of document.querySelectorAll(".tasks button, .tasks a")) {
  button.addEventListener("click", () => {
    if (button.matches("a")) sessionStorage.setItem("play-menu-sound", "1");
    buttonSound.currentTime = 0;
    buttonSound.play().catch(() => {
      // Воспроизведение может быть запрещено настройками браузера.
    });
  });
}
