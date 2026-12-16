// Apply the persisted theme before first paint to avoid a flash.
// 外部文件而非 inline: 服务端 CSP 为 script-src 'self', inline 会被拦截.
(function () {
  var stored = null
  try { stored = localStorage.getItem('xdl-dashboard-theme') } catch (error) { /* ignore */ }
  var dark = stored === 'dark' || (stored !== 'light' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  document.querySelector('meta[name="theme-color"]').content = dark ? '#14171c' : '#f3f0e9'
})()