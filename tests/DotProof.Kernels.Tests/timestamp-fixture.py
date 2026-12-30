# Makes the timestamp test fixture with OpenTimestamps' own Python library, so DotProof is tested against bytes it did not write.
#
#   pip install opentimestamps==0.5.0
#   python timestamp-fixture.py        (run it in this directory)
#
# The receipt is gate3-fixture.receipt.json. Its hash goes through the steps a real calendar gives (a random suffix, the
# calendar's tree, a Bitcoin transaction, the block's tree) into a block made here at the lowest difficulty, because a real
# block takes hours and can't be made on demand. Everything is fixed, so running it again gives the same bytes.
import hashlib
import struct

from bitcoin.core import CBlock, CMutableTransaction, CTxIn, CTxOut, COutPoint, CScript
from bitcoin.core.script import OP_RETURN
from opentimestamps.bitcoin import make_timestamp_from_block
from opentimestamps.core.notary import PendingAttestation
from opentimestamps.core.op import OpAppend, OpPrepend, OpSHA256
from opentimestamps.core.serialize import BytesSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile, make_merkle_tree, Timestamp

HEIGHT = 1000
TIME = 1798675200  # 2026-12-31 00:00 UTC


def h(text):
    return hashlib.sha256(text.encode()).digest()


with open('gate3-fixture.receipt.json', 'rb') as f:
    stamp = DetachedTimestampFile.from_fd(OpSHA256(), f)

node = stamp.timestamp.ops.add(OpAppend(h('nonce')[:16])).ops.add(OpSHA256())
node = node.ops.add(OpPrepend(struct.pack('>L', TIME))).ops.add(OpAppend(h('calendar')[:8]))
node.attestations.add(PendingAttestation('https://alice.btc.calendar.opentimestamps.org'))
tip = make_merkle_tree([node.ops.add(OpSHA256())] + [Timestamp(h(f'other {i}')) for i in range(4)])


def tx(script, n):
    return CMutableTransaction([CTxIn(COutPoint(h(f'coin {n}'), n))], [CTxOut(1000, script)])


txs = [tx(CScript([OP_RETURN, tip.msg if n == 2 else h(f'note {n}')]), n) for n in range(5)]
nonce = 0
while True:
    block = CBlock(4, h('previous block'), b'\0' * 32, TIME, 0x207fffff, nonce, vtx=txs)
    block = CBlock(4, h('previous block'), block.calc_merkle_root(), TIME, 0x207fffff, nonce, vtx=txs)
    if int.from_bytes(block.GetHash(), 'little') <= 0x7fffff << 232:
        break
    nonce += 1

tip.merge(make_timestamp_from_block(tip.msg, block, HEIGHT))
ctx = BytesSerializationContext()
stamp.serialize(ctx)
with open('gate3-fixture.receipt.json.ots', 'wb') as f:
    f.write(ctx.getbytes())
with open('gate3-fixture.blocks.txt', 'w', newline='\n') as f:
    f.write('# Made by timestamp-fixture.py at the lowest difficulty. Not a real Bitcoin block.\n')
    f.write(f'{HEIGHT} {block.get_header().serialize().hex()}\n')
