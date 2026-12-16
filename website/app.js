const studies = ['PXD', 'MSV7', 'MSV8'];
const fidelity = {
  MCC: {
    drop: ['164/028 330/141 102/004 679/004','173/004 266/022 120/003 361/043','219/026 429/046 108/002 661/006'],
    keep: ['163/024 294/068 099/001 657/015','193/004 273/007 141/009 382/007','232/006 376/023 109/009 643/006']
  },
  AUROC: {
    drop: ['764/019 835/022 693/002 930/000','783/006 734/010 722/010 818/016','774/023 801/050 718/003 912/003'],
    keep: ['767/008 809/013 679/002 923/002','780/003 733/005 722/006 818/005','779/016 783/044 706/003 901/002']
  }
};
const ablation = {
  MCC: ['679 652/004 287/042 627/030','361 361/017 234/060 321/005','661 638/021 535/002 596/017'],
  AUROC: ['931 928/003 734/008 913/003','818 798/009 719/025 786/008','912 906/003 837/001 892/002']
};
function makeTable(target, caption, headers, values) {
  const rows = values.map((row, i) => {
    const cells = row.split(' ').map(cell => {
      const [score, deviation] = cell.split('/');
      const result = '0.' + score + (deviation ? ' ± 0.' + deviation : '');
      return '<td class="num">' + result + '</td>';
    });
    return '<tr><th scope="row">' + studies[i] + '</th>' + cells.join('') + '</tr>';
  });
  target.innerHTML = '<div class="table-wrap"><table><caption>' + caption + '</caption><thead><tr><th scope="col">Study</th>' +
    headers.map(header => '<th scope="col">' + header + '</th>').join('') +
    '</tr></thead><tbody>' + rows.join('') + '</tbody></table></div>';
}
const metric = document.querySelector('#metric');
const policy = document.querySelector('#policy');
const modalityMetric = document.querySelector('#ablation-metric');
function updateFidelity() {
  const headers = [
    ['Low', 'Low'],
    ['Low', 'High'],
    ['High', 'Low'],
    ['High', 'High']
  ].map(([train, test]) => '<span>Train ' + train + '</span><span>Test ' + test + '</span>');
  makeTable(document.querySelector('#matrix'), metric.value + ' · Mean ± standard deviation over three runs',
    headers, fidelity[metric.value][policy.value]);
}
function updateAblation() {
  const target = document.querySelector('#ablation');
  makeTable(target, modalityMetric.value + ' · Held-out High labels', ['ESM-2','ESM3 sequence','ESM3 structure','ESM3 both'], ablation[modalityMetric.value]);
  const note = document.createElement('p');
  note.className = 'note';
  note.textContent = 'ESM3 values are means ± standard deviations across three runs. ESM-2 values are the reported baseline means.';
  if (modalityMetric.value === 'AUROC') note.textContent += ' The final ablation record gives PXD ESM-2 as 0.931. The earlier ESM-2 matrix reports 0.930; the baseline runs needed to resolve the difference were unavailable.';
  target.append(note);
}
metric.addEventListener('change', updateFidelity);
policy.addEventListener('change', updateFidelity);
modalityMetric.addEventListener('change', updateAblation);
updateFidelity();
updateAblation();
