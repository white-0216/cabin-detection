// Optional browser acceptance: npm install --no-save --package-lock=false playwright@1.62.1
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const root = path.resolve(__dirname, '..');
const screenshotDir = process.env.SCREENSHOT_DIR ? path.resolve(process.env.SCREENSHOT_DIR) : null;
if (screenshotDir) fs.mkdirSync(screenshotDir, {recursive:true});
const child = spawn(process.env.PYTHON || 'python', ['live-web/serve.py', '--mode', 'mock', '--port', '0'], {cwd:root});
let browser;
(async () => {
    const base = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Mock server startup timed out')), 10000);
        let text = '';
        child.stdout.on('data', chunk => {
            text += chunk;
            const match = text.match(/http:\/\/127\.0\.0\.1:\d+/);
            if (match) {clearTimeout(timer);resolve(match[0]);}
        });
        child.on('error', reject);
        child.on('exit', code => {clearTimeout(timer);reject(new Error(`Server exited ${code}`));});
    });
    browser = await chromium.launch({headless:true, ...(process.env.BROWSER_CHANNEL ? {channel:process.env.BROWSER_CHANNEL} : {})});
    const page = await browser.newPage({viewport:{width:1440,height:1000}, reducedMotion:'reduce'});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('dialog', dialog => dialog.accept());
    async function screenshot(name) {
        if (screenshotDir) await page.screenshot({path:path.join(screenshotDir, name), fullPage:true, animations:'disabled'});
    }
    await page.goto(base);
    await page.waitForFunction(() => document.querySelector('#mode-badge').textContent.includes('模拟开发模式'));
    assert.equal(await page.locator('#mock-controls').getAttribute('open'), null);
    assert.equal(await page.locator('#summary-driver .summary-state').textContent(), '等待检测');
    assert.equal((await page.locator('#checks-rear').textContent()).includes('等待检测'), true);
    async function scenario(value, status) {
        await page.selectOption('#mock-scenario', value);
        await page.click('#apply-scenario');
        await page.waitForFunction(status => document.querySelector('#live-status').textContent.includes(status), status);
    }
    await page.locator('#mock-controls').evaluate(node => {node.open = true;});
    await page.getByRole('button', {name:'人脸与属性', exact:true}).click();
    assert.ok((await page.locator('#demo-focus-status').textContent()).includes('未启用'));
    assert.ok((await page.locator('#demo-focus-readings').textContent()).includes('未启用'));
    await page.getByRole('button', {name:'全部概览', exact:true}).click();
    await page.selectOption('#preview-mode', 'full');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.locator('#live-image').waitFor({state:'visible'});
    await page.waitForFunction(() => /网页更新：[\d.]+ 帧/.test(document.querySelector('#display-rate').textContent));
    assert.ok((await page.locator('#abnormal-text').textContent()).includes('头部前倾'));
    assert.ok(await page.locator('#event-list li').count() > 0);
    await page.locator('#mock-controls > summary').click();
    await screenshot('01-full-running.png');
    await page.locator('#mock-controls > summary').click();
    assert.ok((await page.locator('#checks-codriver').textContent()).includes('未系'));
    assert.ok((await page.locator('#checks-codriver').textContent()).includes('头部前倾'));
    assert.equal(await page.locator('#more-attributes').getAttribute('open'), null);
    const focusControls=[];
    page.on('request', request => {if(request.url().endsWith('/api/control') && request.method()==='POST') focusControls.push(request.postData());});
    for(const key of ['occupants','pose','belt','babyseat','face','danger','seats']) {
        await page.locator(`[data-demo-focus="${key}"]`).click();
        assert.equal(await page.locator(`[data-demo-focus="${key}"]`).getAttribute('aria-pressed'), 'true');
        assert.equal(await page.locator('#demo-focus-panel').isVisible(), true);
        assert.ok((await page.locator('#demo-focus-shooting').textContent()).length > 5);
    }
    assert.equal(focusControls.length,0,'focus selection must not control inference');
    await page.locator('[data-demo-focus="belt"]').click();
    assert.ok((await page.locator('#demo-focus-readings').textContent()).includes('未系'));
    await screenshot('09-focus-belt.png');
    await page.locator('[data-demo-focus="face"]').click();
    assert.ok((await page.locator('#demo-focus-readings').textContent()).includes('18-100'));
    assert.ok((await page.locator('#demo-focus-limit').textContent()).includes('接口未提供人脸位置'));
    assert.equal(await page.locator('#attention-list').isVisible(),true);
    const attention = await page.locator('#attention-list').textContent();
    assert.ok(attention.includes('安全带未系'));
    assert.ok(attention.includes('头部前倾'));
    assert.ok((await page.locator('#demo-focus-status').textContent()).includes('第 '));
    const aligned = await page.evaluate(() => displayedFrameMeta.frameId === currentState.frame_id &&
        document.querySelector('#result-frame-context').textContent.includes(`第 ${currentState.frame_id+1} 帧`));
    assert.equal(aligned,true);
    await screenshot('10-focus-face.png');
    const decodeFailure = await page.evaluate(async () => {
        const before = displayedFrameMeta.frameId;
        const fake = {...snapshot, mode:'pi', frame_key:snapshot.frame_key+':invalid',
            frame:{...snapshot.frame,frame_id:888,ui_state:{...snapshot.frame.ui_state,frame_id:888},jpeg:'invalid'}};
        await renderLive(fake,requestEpoch);
        return {before,after:displayedFrameMeta.frameId,label:document.querySelector('#result-frame-context').textContent};
    });
    assert.equal(decodeFailure.after,decodeFailure.before);
    assert.ok(!decodeFailure.label.includes('889'));

    await page.locator('[data-demo-focus="overview"]').click();
    assert.equal(await page.locator('#demo-focus-panel').isHidden(),true);
    assert.equal(await page.locator('#overview-readings').getAttribute('open'), '');
    assert.equal(await page.locator('#delete-result').isDisabled(), true);
    await page.click('#pause-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '已暂停');
    assert.equal(await page.locator('#display-rate').textContent(), '网页更新：—');
    assert.ok((await page.locator('#live-freshness').textContent()).includes('结果定格'));
    assert.ok((await page.locator('#result-frame-context').textContent()).includes('已暂停'));
    await page.locator('[data-demo-focus="face"]').click();
    assert.ok((await page.locator('#demo-focus-status').textContent()).includes('已定格'));
    assert.equal(await page.locator('#attention-list').isVisible(),true);
    await screenshot('02-paused.png');
    await page.locator('[data-demo-focus="overview"]').click();
    await page.click('#pause-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.evaluate(() => fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'pause'})}));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '已暂停' && document.querySelector('#live-freshness').textContent.includes('结果定格'));
    await page.evaluate(() => fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'resume'})}));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理' && document.querySelector('#live-freshness').textContent.includes('持续更新'));
    await page.click('#stop-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('已停止'));
    assert.ok((await page.locator('#live-freshness').textContent()).includes('最后一帧'));
    assert.ok((await page.locator('#result-frame-context').textContent()).includes('已停止'));
    await screenshot('03-stopped.png');
    await page.selectOption('#preview-mode', 'pose');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    assert.equal(await page.locator('#driver-age').textContent(), '未启用');
    await page.click('#stop-live');
    await page.selectOption('#preview-mode', 'full');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.waitForFunction(() => document.querySelector('#driver-age').textContent === '18-100');
    await page.click('#stop-live');
    await scenario('busy', '设备被占用');
    assert.equal(await page.locator('#start-live').isDisabled(), true);
    assert.ok((await page.locator('#occupancy').textContent()).includes('小李'));
    assert.equal(await page.locator('#live-image').isHidden(), true);
    for (const [name, count] of [['multiple', 3], ['empty', 0], ['occluded', 1], ['danger', 1]]) {
        await scenario(name, '正在推理');
        await page.waitForFunction(([name, count]) =>
            document.querySelector('#live-image').src.endsWith('/fixtures/detection.svg#' + name) &&
            document.querySelector('#live-targets').textContent === String(count), [name, count]);
        const eventDiagnosis = await page.evaluate(() => ({scenario:snapshot?.frame?.scenario, events:snapshot?.frame?.events, history:eventHistory.length, html:document.querySelector('#event-list').innerHTML}));
        assert.ok(await page.locator('#event-list li').count() > 0, `${name}: ${JSON.stringify(eventDiagnosis)}`);
        assert.equal(await page.locator('#live-fps').textContent(), '模拟');
        if (name === 'multiple') assert.equal(await page.locator('#summary-driver .summary-state').textContent(), '有人');
        if (name === 'empty') {
            assert.equal(await page.locator('#driver-status-badge').textContent(), '无人');
            assert.equal(await page.locator('#codriver-status-badge').textContent(), '无人');
        }
        if (name === 'occluded') {
            const diagnosis = await page.evaluate(() => ({profile:snapshot?.profile, reading:snapshot?.frame?.observations?.['codriver.age'], raw:snapshot?.frame?.ui_state?.codriver_age}));
            assert.equal(await page.locator('#codriver-age').textContent(), '待复核', JSON.stringify(diagnosis));
            assert.ok((await page.locator('#abnormal-text').textContent()).includes('判断依据不足'));
            assert.ok((await page.locator('#abnormal-bar').getAttribute('class')).includes('review'));
        }
        if (name === 'danger') {
            assert.ok((await page.locator('#abnormal-text').textContent()).includes('脚踩仪表台'));
            assert.ok((await page.locator('#summary-codriver').getAttribute('class')).includes('alert'));
        }
        await screenshot(`04-${name}.png`);
    }
    await scenario('error', '模拟异常');
    assert.ok((await page.locator('#live-freshness').textContent()).includes('异常中断'));
    await scenario('completed', '检测完成');
    await page.locator('#live-image').waitFor({state:'visible'});
    // Disconnecting with an already-rendered frame must retain the frame and report connection loss, not backend error.
    await page.route('**/api/live*', route => route.abort('failed'));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('连接中断'));
    assert.equal(await page.locator('#live-image').isVisible(), true);
    assert.equal(await page.locator('#live-freshness').textContent(), '连接中断 · 保留最后画面');
    await page.unrouteAll({behavior:'wait'});
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('检测完成'));
    await page.click('#delete-result');
    await page.waitForFunction(() => document.querySelector('#action-message').textContent.includes('已删除'));
    assert.equal(await page.locator('#live-image').getAttribute('src'), null);
    assert.equal(await page.locator('#display-rate').textContent(), '网页更新：—');
    await page.reload();
    await page.waitForFunction(() => document.querySelector('#mode-badge').textContent.includes('模拟开发模式'));
    assert.equal(await page.locator('#live-image').getAttribute('src'), null);
    assert.equal(await page.locator('#summary-driver .summary-state').textContent(), '等待检测');
    assert.equal(await page.locator('#sys-targets').textContent(), '—');
    await page.locator('#mock-controls').evaluate(node => {node.open = true;});
    await page.route('**/api/live*', route => route.abort('failed'));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('连接中断'));
    assert.ok((await page.locator('#status-dot').getAttribute('class')).includes('offline'));
    assert.ok((await page.locator('#result-frame-context').textContent()).includes('已断开'));
    await screenshot('05-offline.png');
    await page.unrouteAll({behavior:'wait'});
    await scenario('running', '正在推理');
    await page.locator('#live-image').waitFor({state:'visible'});
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth+2), false, 'mobile overflow');
    await page.locator('#mock-controls > summary').click();
    await screenshot('06-mobile-running.png');
    await page.locator('[data-demo-focus="danger"]').click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth+2),false);
    await screenshot('11-mobile-focus.png');
    await page.locator('[data-demo-focus="overview"]').click();
    // A responsive server with a stalled stream must not be labelled continuously live.
    await page.route('**/api/live*', async route => {
        const response = await route.fetch();
        const data = await response.json();
        data.status = 'running'; data.frame_age_s = 8; delete data.frame;
        await route.fulfill({response, json:data});
    });
    await page.waitForFunction(() => document.querySelector('#live-freshness').textContent.includes('结果更新延迟'));
    assert.equal(await page.locator('#live-info-warning').isVisible(), true);
    assert.ok((await page.locator('#result-frame-context').textContent()).includes('更新延迟'));
    await screenshot('07-stalled.png');
    await page.unrouteAll({behavior:'wait'});
    await page.waitForFunction(() => document.querySelector('#live-freshness').textContent.includes('持续更新'));
    // Isolate direct renderer assertions from the live polling loop.
    await page.evaluate(async () => {await command('pause'); busy=true; ++requestEpoch;});
    await page.evaluate(() => updateUI({...defaultState, frame_id:8, rear_passenger_count:2, codriver_present:true, codriver_abnormal:true,
        codriver_abnormal_type:'foot_on_dashboard'}, 'full', {
        rear_passenger_count:{state:'unknown', value:null}, rear_babyseat_count:{state:'reported', value:0},
        'codriver.present':{state:'reported', value:true}, 'codriver.danger':{state:'unknown', value:null}
    }));
    assert.equal(await page.locator('#sys-rear').textContent(), '—');
    assert.ok((await page.locator('#summary-rear').getAttribute('class')).includes('review'));
    assert.ok((await page.locator('#summary-rear .summary-state').textContent()).includes('—'));
    assert.ok((await page.locator('#abnormal-bar').getAttribute('class')).includes('review'));
    assert.ok((await page.locator('#abnormal-text').textContent()).includes('判断依据不足'));
    await page.evaluate(() => updateFreshness({status:'running', mode:'pi', frame_age_s:8}));
    assert.ok((await page.locator('#live-freshness').textContent()).includes('结果更新延迟'));
    assert.equal(await page.locator('#live-info-warning').isHidden(), false);
    await page.evaluate(() => updateFreshness({status:'paused', mode:'pi', frame_age_s:8}));
    assert.ok((await page.locator('#live-freshness').textContent()).includes('结果定格'));
    assert.equal(await page.locator('#live-info-warning').isHidden(), true);
    await page.evaluate(() => updateFreshness({status:'running', mode:'pi', frame_age_s:0.1}));
    assert.ok((await page.locator('#live-freshness').textContent()).includes('持续更新'));
    // Waiting for first frame must be visible in the main viewport placeholder and freshness badge.
    const waitingCheck = await page.evaluate(() => {
        const img = document.querySelector('#live-image');
        const ph = document.querySelector('#live-placeholder');
        img.hidden = true;
        ph.hidden = false;
        connected = true;
        updateFreshness({status:'starting', mode:'pi', frame_age_s:null});
        const text = ph.textContent;
        const badgeVisible = !document.querySelector('#live-freshness').hidden;
        img.hidden = false;
        ph.hidden = true;
        updateFreshness({status:'running', mode:'pi', frame_age_s:0.1});
        return {text, badgeVisible};
    });
    assert.equal(waitingCheck.text, '正在等待首帧');
    assert.equal(waitingCheck.badgeVisible, true);
    // Calling updateEventDisplay([]) without new events must not replace existing DOM nodes.
    const sameEventNode = await page.evaluate(() => {
        const firstBefore = document.querySelector('#event-list li');
        updateEventDisplay([]);
        return firstBefore !== null && document.querySelector('#event-list li') === firstBefore;
    });
    assert.equal(sameEventNode, true);
    await page.locator('#more-attributes > summary').click();
    assert.equal(await page.locator('#driver-age').isVisible(), true);
    assert.equal(await page.locator('#driver-confidence-value').isVisible(), true);
    assert.equal(await page.locator('#codriver-confidence-value').isVisible(), true);
    await screenshot('08-expanded-attributes.png');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth+2), false);
    const focusCases = await page.evaluate(() => {
        const read=()=>document.querySelector('#demo-focus-readings').textContent;
        demoFocus='danger';
        updateUI({...defaultState,frame_id:40,codriver_present:true,codriver_abnormal:true,codriver_abnormal_type:'foot_and_head'},'full',{});
        const compound=read();
        const compoundAttention=document.querySelector('#attention-list').textContent;
        updateUI({...defaultState,frame_id:41,codriver_present:true},'full',{'codriver.danger':{state:'unknown',value:null}});
        const unknown=read();
        const unknownAttention=document.querySelector('#attention-list').textContent;
        updateUI({...defaultState,frame_id:42},'full',{'codriver.danger':{state:'no_target',value:null}});
        const empty=read();
        const emptyAttention=document.querySelector('#attention-list').textContent;
        demoFocus='babyseat';
        updateUI({...defaultState,frame_id:43,codriver_babyseat_present:true,codriver_babyseat_dir:'back'},'full',{});
        const seat=read();
        updateUI({...defaultState,frame_id:44,codriver_babyseat_present:true,codriver_babyseat_dir:'back'},'pose',{});
        const disabled=read();
        demoFocus='occupants';updateUI(defaultState,'full',{});
        const waiting=read();
        const waitingAttention=document.querySelector('#attention-list').textContent;
        return {compound,unknown,empty,seat,disabled,waiting,compoundAttention,unknownAttention,emptyAttention,waitingAttention};
    });
    assert.equal((focusCases.compound.match(/已触发/g)||[]).length,2);
    assert.ok(focusCases.unknown.includes('待复核'));
    assert.ok(!focusCases.unknown.includes('未触发'));
    assert.ok(focusCases.empty.includes('无目标'));
    assert.ok(focusCases.seat.includes('后向'));
    assert.ok(focusCases.disabled.includes('未启用'));
    assert.ok(!focusCases.disabled.includes('后向'));
    assert.ok(focusCases.waiting.includes('等待检测'));
    assert.ok(focusCases.compoundAttention.includes('复合异常'));
    assert.ok(focusCases.unknownAttention.includes('姿态判断待复核'));
    assert.ok(!focusCases.unknownAttention.includes('当前无规则告警'));
    assert.ok(focusCases.emptyAttention.includes('当前无规则告警'));
    assert.ok(!focusCases.emptyAttention.includes('复合异常'));
    assert.ok(focusCases.waitingAttention.includes('等待本次检测结果'));
    assert.deepEqual(errors, []);
    console.log('PASS: browser scenarios, observations/events, start/pause/resume/stop, frozen/offline states, occupancy, delete/reload, narrow screen');
    if (screenshotDir) console.log(`Screenshots: ${screenshotDir}`);
})().catch(error => {console.error(error);process.exitCode=1;}).finally(async () => {
    await browser?.close();
    child.kill();
});
