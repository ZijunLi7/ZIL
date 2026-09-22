const links = window.ZIL_LINKS || {};

document.querySelectorAll("[data-link]").forEach((element) => {
  const href = links[element.dataset.link];
  if (href) element.href = href;
});

document.querySelectorAll("[data-youtube-id]").forEach((poster) => {
  poster.addEventListener("click", (event) => {
    event.preventDefault();

    const iframe = document.createElement("iframe");
    iframe.src = `https://www.youtube.com/embed/${poster.dataset.youtubeId}?autoplay=1&rel=0`;
    iframe.title = "ZIL overview video";
    iframe.allow = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share";
    iframe.referrerPolicy = "strict-origin-when-cross-origin";
    iframe.allowFullscreen = true;

    poster.replaceWith(iframe);
  });
});
