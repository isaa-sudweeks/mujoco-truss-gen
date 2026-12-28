for (const card of document.querySelectorAll(".card[data-rank]")) {
  const thumbnail = card.querySelector("a");
  const { name } = card.dataset;
  thumbnail.href = `robot.html#${encodeURIComponent(name)}`;
  thumbnail.setAttribute("aria-label", `Watch the controller drive ${name}`);
}
