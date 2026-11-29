// Classic script so the desk demo can run from a file URL.
function bindWipe(well, divider, slider) {
  const paint = () => well.style.setProperty("--split", `${slider.value}%`);
  const drag = (event) => {
    const { left, width } = well.getBoundingClientRect();
    const percent = Math.round(100 * (event.clientX - left) / width);
    slider.value = Math.max(0, Math.min(100, percent));
    paint();
  };
  slider.addEventListener("input", paint);
  divider.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    divider.setPointerCapture(event.pointerId);
    drag(event);
  });
  divider.addEventListener("pointermove", (event) => {
    if (divider.hasPointerCapture(event.pointerId)) drag(event);
  });
  divider.addEventListener("lostpointercapture", () => {
    slider.dispatchEvent(new Event("change", { bubbles: true }));
  });
  paint();
  return paint;
}
