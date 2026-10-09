/** Parse comma-delimited CSV without losing quoted delimiters or line breaks. */
export function parseCsv(input: string): string[][] {
  const text = input.replace(/^\uFEFF/, '');
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  let closedQuote = false;

  const finishField = () => {
    row.push(field);
    field = '';
    closedQuote = false;
  };
  const finishRow = () => {
    finishField();
    if (row.some((value) => value !== '')) rows.push(row);
    row = [];
  };

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quoted) {
      if (char === '"') {
        if (text[index + 1] === '"') {
          field += '"';
          index += 1;
        } else {
          quoted = false;
          closedQuote = true;
        }
      } else {
        field += char;
      }
      continue;
    }

    if (char === ',') {
      finishField();
    } else if (char === '\n' || char === '\r') {
      finishRow();
      if (char === '\r' && text[index + 1] === '\n') index += 1;
    } else if (closedQuote) {
      throw new Error('Invalid CSV: unexpected text after a closing quote.');
    } else if (char === '"') {
      if (field !== '') throw new Error('Invalid CSV: quote inside an unquoted field.');
      quoted = true;
    } else {
      field += char;
    }
  }

  if (quoted) throw new Error('Invalid CSV: an opening quote has no closing quote.');
  if (field !== '' || row.length > 0 || closedQuote) finishRow();
  return rows;
}

export function serializeCsv(rows: string[][]): string {
  return rows.map((row) => row.map((value) => (
    /[",\r\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value
  )).join(',')).join('\r\n');
}
