const videoHosts = new Set(["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"]);
const embedHosts = new Set(["youtube-nocookie.com", "www.youtube-nocookie.com"]);

function startSeconds(value) {
  const match = /^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$/i.exec(value);
  if (!match) return 0;
  const seconds = Number(match[1] || 0) * 3600 + Number(match[2] || 0) * 60 + Number(match[3] || 0);
  return Number.isSafeInteger(seconds) ? seconds : 0;
}

export function parseYouTubeLink(input) {
  const text = input.trim();
  if (!text || /[\s\\]/.test(text)) return null;
  let url;
  try {
    url = new URL(/^https?:\/\//i.test(text) ? text : "https://" + text);
  } catch {
    return null;
  }
  if (url.username || url.password || url.port) return null;
  const host = url.hostname;
  const path = url.pathname.replace(/\/$/, "");
  let id;
  if (host === "youtu.be" || host === "www.youtu.be") {
    id = path.slice(1);
  } else if (videoHosts.has(host)) {
    id = path === "/watch" ? url.searchParams.get("v") : /^\/(?:shorts|live|embed)\/([^/]+)$/.exec(path)?.[1];
  } else if (embedHosts.has(host)) {
    id = /^\/embed\/([^/]+)$/.exec(path)?.[1];
  }
  if (!id || !/^[A-Za-z0-9_-]{11}$/.test(id)) return null;

  const hash = new URLSearchParams(url.hash.slice(1));
  const seconds = startSeconds(url.searchParams.get("t") || url.searchParams.get("start") || hash.get("t") || "");
  const embed = new URL("https://www.youtube-nocookie.com/embed/" + id);
  const watch = new URL("https://www.youtube.com/watch");
  embed.searchParams.set("playsinline", "1");
  watch.searchParams.set("v", id);
  if (seconds) watch.searchParams.set("t", seconds + "s");
  return { embed: embed.href, watch: watch.href };
}
