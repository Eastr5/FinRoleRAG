'use strict';
const byId = (id) => document.getElementById(id);
const url = '/api/settings/subjects';
let saved;

function keyHint() {
  const changed = byId('endpoint').value.trim().replace(/\/+$/, '') !== saved.base_url;
  const keep = saved.has_key && !changed;
  byId('clear-row').hidden = !keep;
  if (!keep) byId('clear-key').checked = false;
  byId('api-key').disabled = byId('clear-key').checked;
  byId('key-hint').textContent = changed && saved.has_key
    ? '更换接口后，请为新地址填写密钥。'
    : keep ? '已配置。留空可保留当前密钥。' : '尚未配置密钥。本机免鉴权接口可留空。';
}

function render(config, prefix = '') {
  saved = config;
  byId('enabled').checked = config.enabled;
  byId('endpoint').value = config.base_url;
  byId('model-id').value = config.model;
  byId('api-key').value = '';
  byId('clear-key').checked = false;
  keyHint();
  byId('controls').disabled = false;
  byId('settings-status').textContent = prefix + (config.ready ? '按需提取可用。'
    : config.enabled ? '配置尚未完成，当前使用规则提取。' : '按需模型提取已关闭。');
}

async function request(options) {
  const response = await fetch(url, { cache: 'no-store', ...options });
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : '无法读取或保存配置。');
  return data;
}

byId('endpoint').addEventListener('input', keyHint);
byId('clear-key').addEventListener('change', keyHint);
byId('subject-settings').addEventListener('submit', async (event) => {
  event.preventDefault();
  const config = { enabled: byId('enabled').checked, base_url: byId('endpoint').value.trim(),
    model: byId('model-id').value.trim() };
  if (byId('clear-key').checked) config.api_key = '';
  else if (byId('api-key').value.trim()) config.api_key = byId('api-key').value.trim();
  byId('controls').disabled = true;
  byId('settings-status').textContent = '正在保存…';
  try {
    render(await request({method: 'PUT', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(config)}), '设置已保存。');
  } catch (e) {
    byId('controls').disabled = false;
    byId('settings-status').textContent = e.message;
  }
});
request().then((data) => render(data)).catch((e) => { byId('settings-status').textContent = e.message; });
