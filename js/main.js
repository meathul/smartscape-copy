function showPage(pageId) {
  document.querySelectorAll('.page').forEach(page => {
    page.classList.remove('active');
  });
  document.getElementById(pageId).classList.add('active');
}

document.querySelectorAll('.region-btn')?.forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.region-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  });
});

// Dashboard: inject prediction if available
(function attachPredictionToDashboard() {
  const get = (k) => sessionStorage.getItem(k) ?? localStorage.getItem(k);
  const predRaw = get('smartscape_prediction');
  const resultRaw = get('smartscape_result');

  const container = document.querySelector('.analytics-panel') || document.body;
  let predEl = document.getElementById('prediction-display');
  if (!predEl) {
    predEl = document.createElement('div');
    predEl.id = 'prediction-display';
    predEl.style.marginTop = '1rem';
    predEl.style.padding = '12px';
    predEl.style.border = '1px solid #e5e7eb';
    predEl.style.borderRadius = '8px';
    predEl.style.background = '#fafafa';
    container.prepend(predEl);
  }

  if (!predRaw && !resultRaw) {
    predEl.innerHTML = '<h3 style="margin:0 0 8px 0;">Model Prediction</h3><div>No prediction available yet.</div>';
    return;
  }

  const result = resultRaw ? JSON.parse(resultRaw) : null;
  const usedIdx = result?.used_row_index ?? 'NA';
  const features = Array.isArray(result?.features_used) ? result.features_used.join(', ') : 'NA';
  const predVal = predRaw ? Number(predRaw) : (result?.prediction ?? 'NA');

  predEl.innerHTML = `
    <h3 style="margin:0 0 8px 0;">Model Prediction</h3>
    <div><strong>Prediction:</strong> ${predVal}</div>
    <div><strong>Used Row Index:</strong> ${usedIdx}</div>
    <div><strong>Features Used:</strong> ${features}</div>
  `;
})();
