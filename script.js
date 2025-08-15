  const $$ = (sel) => document.querySelector(sel);
  const out = $$('#output');
  const logBox = $$('#log');
  let lastAction = null;

  function log(msg){
    logBox.innerHTML += "\n" + msg;
    logBox.scrollTop = logBox.scrollHeight;
  }
  function clearLog(){ logBox.textContent = ''; }
  function clearAll(){ $$('#matrixInput').value=''; out.innerHTML=''; logBox.textContent='Pronto.'; }

  function loadExample(kind){
    const examples = {
      spd: `4 1 1\n1 3 0\n1 0 2`,
      rect: `1 1\n1 0\n0 1\n1 -1`
    };
    $$('#matrixInput').value = examples[kind] || examples.spd;
    log('Exemplo carregado: ' + (kind==='rect' ? 'retangular 4x2' : 'SPD 3x3'));
  }

  function fmt(x){
    const p = +$$('#precision').value;
    if (!isFinite(x)) return String(x);
    const v = Math.abs(x) < 1e-14 ? 0 : x; // evita -0
    return Number(v).toFixed(p);
  }

  function parseMatrix(text){
    // aceita espaços, vírgulas; linhas: \n ou ;
    const rows = text.trim().split(/[;\n]+/).map(r => r.trim()).filter(Boolean);
    if (rows.length === 0) throw new Error('Entrada vazia.');
    const A = rows.map(r => r.split(/[\s,]+/).filter(Boolean).map(Number));
    const m = A.length, n = Math.max(...A.map(r => r.length));
    // normaliza linhas (completa com zeros se necessário)
    A.forEach(r => { while(r.length < n) r.push(0); });
    // valida números
    for (let i=0;i<m;i++) for (let j=0;j<n;j++) if (!isFinite(A[i][j])) throw new Error(`Valor inválido em (${i+1},${j+1}).`);
    return {A, m, n};
  }

  function clone(A){ return A.map(r => r.slice()); }
  function eye(n){ const I = Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=> i===j?1:0)); return I; }
  function zeros(m,n){ return Array.from({length:m},()=>Array.from({length:n},()=>0)); }
  function dot(x,y){ let s=0; for(let i=0;i<x.length;i++) s+= x[i]*y[i]; return s; }
  function norm(v){ return Math.sqrt(dot(v,v)); }

  function col(A, j){ return A.map(r => r[j]); }
  function setCol(M, j, v){ for(let i=0;i<M.length;i++) M[i][j]=v[i]; }

  function renderMatrix(M, name){
    const p = document.createElement('div');
    p.innerHTML = `<div class="matrix-title">${name}</div>`;
    const tbl = document.createElement('table');
    (M||[]).forEach(row => {
      const tr = document.createElement('tr');
      row.forEach(x => { const td=document.createElement('td'); td.textContent = fmt(x); tr.appendChild(td); });
      tbl.appendChild(tr);
    });
    p.appendChild(tbl);
    out.appendChild(p);
  }

  function clearOutput(){ out.innerHTML=''; }

  // Modified Gram-Schmidt: retorna Q (m x n), R (n x n)
  function mgs(A){
    const m = A.length, n = A[0].length;
    const Q = zeros(m,n), R = zeros(n,n);
    for (let k=0;k<n;k++){
      let v = col(A,k).slice();
      for (let i=0;i<k;i++){
        const qi = col(Q,i);
        const rik = dot(qi, v); R[i][k] = rik;
        v = v.map((vi,idx)=> vi - rik*Q[idx][i]);
      }
      const rkk = norm(v); R[k][k] = rkk;
      if (rkk < 1e-12){
        log(`Aviso: coluna ${k+1} é (quase) dependente -> norma ~ 0.`);
        setCol(Q,k, Array(m).fill(0));
      } else {
        setCol(Q,k, v.map(vi => vi/rkk));
      }
    }
    return {Q,R};
  }

  function multiply(A,B){
    const m=A.length, n=A[0].length, p=B[0].length;
    const C = zeros(m,p);
    for(let i=0;i<m;i++){
      for(let k=0;k<n;k++){
        const aik = A[i][k];
        for(let j=0;j<p;j++) C[i][j] += aik*B[k][j];
      }
    }
    return C;
  }

  // LU com pivoteamento parcial: P*A = L*U
  function luDecomposition(Ain){
    const A = clone(Ain); const n = A.length;
    for (const r of A) if (r.length !== n) throw new Error('LU requer matriz quadrada (n×n).');
    const L = eye(n), U = clone(A), P = eye(n);
    for (let k=0;k<n;k++){
      // pivô: maior |U[i][k]| para i>=k
      let pivot = k, maxv = Math.abs(U[k][k]);
      for (let i=k+1;i<n;i++){
        if (Math.abs(U[i][k]) > maxv){ maxv = Math.abs(U[i][k]); pivot = i; }
      }
      if (maxv < 1e-14) throw new Error(`Pivô ~ 0 na coluna ${k+1}. Matriz singular.`);
      if (pivot !== k){
        // troca linhas em U, P e L (até coluna k-1 em L)
        [U[k], U[pivot]] = [U[pivot], U[k]];
        [P[k], P[pivot]] = [P[pivot], P[k]];
        for(let j=0;j<k;j++){
          const tmp = L[k][j]; L[k][j] = L[pivot][j]; L[pivot][j] = tmp;
        }
      }
      for (let i=k+1;i<n;i++){
        L[i][k] = U[i][k] / U[k][k];
        for (let j=k;j<n;j++) U[i][j] -= L[i][k] * U[k][j];
      }
    }
    return {P,L,U};
  }

  function showResidual(label, A, B){
    // mostra ||A - B||_F
    const m=A.length, n=A[0].length;
    let s=0; for(let i=0;i<m;i++) for(let j=0;j<n;j++){ const d=A[i][j]-B[i][j]; s += d*d; }
    const fro = Math.sqrt(s);
    const p = document.createElement('p');
    p.className = 'hint'; p.textContent = `${label}: erro Frobenius ≈ ${fmt(fro)}`;
    out.appendChild(p);
  }

  function runGramSchmidt(){
    try{
      clearOutput(); clearLog();
      const {A} = parseMatrix($$('#matrixInput').value);
      log('Executando Gram-Schmidt (modificado)...');
      const {Q,R} = mgs(A);
      renderMatrix(Q,'Q (colunas ortonormais)');
      renderMatrix(R,'R (triangular superior)');
      const QR = multiply(Q,R);
      showResidual('Verificação A ≈ Q·R', A, QR);
      lastAction = runGramSchmidt;
    } catch(e){ out.textContent = 'Erro: ' + e.message; log('Erro: '+e.message); }
  }

  function runQR(){
    try{
      clearOutput(); clearLog();
      const {A} = parseMatrix($$('#matrixInput').value);
      log('Decompondo A = Q·R via MGS...');
      const {Q,R} = mgs(A);
      renderMatrix(Q,'Q');
      renderMatrix(R,'R');
      const QR = multiply(Q,R);
      showResidual('Verificação A ≈ Q·R', A, QR);
      lastAction = runQR;
    } catch(e){ out.textContent = 'Erro: ' + e.message; log('Erro: '+e.message); }
  }

  function runLU(){
    try{
      clearOutput(); clearLog();
      const {A} = parseMatrix($$('#matrixInput').value);
      log('Decompondo P·A = L·U (pivoteamento parcial)...');
      const {P,L,U} = luDecomposition(A);
      renderMatrix(P,'P (permutação)');
      renderMatrix(L,'L (triangular inferior, diag=1)');
      renderMatrix(U,'U (triangular superior)');
      const PA = multiply(P,A);
      const LU = multiply(L,U);
      showResidual('Verificação P·A ≈ L·U', PA, LU);
      lastAction = runLU;
    } catch(e){ out.textContent = 'Erro: ' + e.message; log('Erro: '+e.message); }
  }

  // atalhos
  document.addEventListener('keydown', (ev)=>{
    if (ev.key === 'Enter' && !ev.shiftKey){ if (lastAction){ ev.preventDefault(); lastAction(); } }
    if ((ev.ctrlKey||ev.metaKey) && ev.key.toLowerCase()==='l'){ ev.preventDefault(); out.innerHTML=''; log('Saída limpa.'); }
    if ((ev.ctrlKey||ev.metaKey) && ev.key.toLowerCase()==='e'){ ev.preventDefault(); loadExample('spd'); }
  });

  // pré-carrega exemplo
  loadExample('spd');
