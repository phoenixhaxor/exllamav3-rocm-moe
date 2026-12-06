from __future__ import annotations
import logging
import torch
from ..model.model import Model
from ..cache.cache import Cache
from ..cache.recurrent import RecurrentCache
from ..tokenizer.tokenizer import Tokenizer
from ..constants import PAGE_SIZE
from ..util import cuda_sync_active

logger = logging.getLogger(__name__)
from ..util.memory import malloc_trim, large_allocs_mmap
from .pagetable import PageTable, is_content_hash, _T1_ROOT_HASH
from .cpu_cache import CPUPageCache
from .draft_confidence import DraftConfidenceCalibrator
import os
import faulthandler
_presample_enable = os.environ.get("EXL3_PRESAMPLE", "1") != "0"
_adapt_window_enable = os.environ.get("EXL3_ADAPT_WINDOW", "0") == "1"   # off: +4% prose, -3% code
_swap_midstream = os.environ.get("EXL3_MOE_CPU_SWAP_MIDSTREAM", "1") != "0"
_mtp_coupled = os.environ.get("EXL3_MTP_COUPLED", "1") != "0"
_mtp_coupled_conf = os.environ.get("EXL3_MTP_COUPLED_CONF", "0") != "0"
_mtp_conf_target = float(os.environ.get("EXL3_MTP_CONF_TARGET", "0.45"))
_mtp_conf_bin = float(os.environ.get("EXL3_MTP_CONF_BIN", "0.25"))
_mtp_no_sync = os.environ.get("EXL3_MTP_NO_SYNC", "0") != "0"
_mtp_graph = os.environ.get("EXL3_MTP_GRAPH", "0") != "0"
_mtp_prof = os.environ.get("EXL3_MTP_PROF", "0") != "0"
# Stall watchdog: a single iterate() that runs longer than this many seconds dumps every thread's stack to stderr and
# ends the process (a supervisor restarts it). A hung GPU <-> CPU-expert handoff otherwise leaves the server spinning
# in a device synchronize forever while its health endpoint still reports healthy. 0 disables
_watchdog_s = float(os.environ.get("EXL3_WATCHDOG_S", 300))
# Heartbeat: while jobs exist, one line to stderr every this many seconds with the iteration count, how long the
# current iteration has run and each job's progress (prompt position / tokens generated), so a stall that never trips
# the watchdog (iterations completing without any job finishing) still leaves a trace. 0 disables
_heartbeat_s = float(os.environ.get("EXL3_HEARTBEAT_S", 60))
from .adaptive_window import AdaptiveWindow
_draft_nb_enable = os.environ.get("EXL3_DRAFT_NB", "1") != "0"
# Decode time granted to decoding jobs after each prefill round that ran beside them, as a fraction of that round's
# duration (0 = the old schedule: one decode round per prefill round)
_decode_share = float(os.environ.get("EXL3_DECODE_SHARE", 0.5))
# MTP drafting beside other jobs: with at least EXL3_MTP_BATCH_MIN decoding jobs (0 = off), a round drafts
# EXL3_MTP_BATCH_DRAFTS tokens per job instead of num_draft_tokens. 0 = no drafts: the target decodes one token per job
# and the MTP layer only writes its K/V for that position (from each job's carry state), so a job left alone drafts
# again at once. With most experts on the CPU every verify row costs expert reads, so batched drafts can cost more
# than they win
_mtp_batch_min = int(os.environ.get("EXL3_MTP_BATCH_MIN", 0))
_mtp_batch_drafts = int(os.environ.get("EXL3_MTP_BATCH_DRAFTS", 0))
_mtp_batch_off_min = int(os.environ.get("EXL3_MTP_BATCH_OFF_MIN", 0))
# Prompt lookup beside other jobs (EXL3_MTP_LOOKUP_BATCH=1): a job whose suffix recurs earlier in its context drafts the
# earlier copy's continuation in place of its MTP draft. The verify window is one width for the whole batch, so the
# other rows are padded; the lookup is used when its rows add at least half as many draft tokens as the padding adds
# verify rows
_mtp_lookup_batch = os.environ.get("EXL3_MTP_LOOKUP_BATCH", "0") != "0"

# Fuse mixed T=1 / T>=2 rows in one unified model.forward() pass, forking only T>=2 rows for core pass 1..T-1
_loop_fused_mixed = os.environ.get("EXL3_LOOP_FUSED_MIXED", "1") != "0"

# EXL3_MB_OVERLAP: decode batches of at least EXL3_MB_OVERLAP_MIN rows run as two micro-batches interleaved at every
# CPU-split MoE layer (Model.forward_overlap), so the GPU computes one micro-batch while the CPU worker computes the
# other's experts. "seq" runs the same split without interleaving (A/B checks). Needs the greenlet package
_mb_overlap = os.environ.get("EXL3_MB_OVERLAP", "0")
_mb_overlap_min = int(os.environ.get("EXL3_MB_OVERLAP_MIN", 3))
# EXL3_PREFILL_GROUP: prompt chunks of several jobs in one prefill round, up to max_chunk_size tokens together, run
# their CPU/streamed experts once over all rows (generator/prefill_group.py). Needs the greenlet package
_pf_group_on = os.environ.get("EXL3_PREFILL_GROUP", "0") != "0"
_pf_group_log = os.environ.get("EXL3_PREFILL_GROUP_LOG", "0") != "0"
_pf_group_max_tokens = int(os.environ.get("EXL3_PREFILL_GROUP_MAX_TOKENS", 4096))
if _pf_group_on:
    try:
        import greenlet as _greenlet
    except ImportError:
        print(" !! EXL3_PREFILL_GROUP needs the greenlet package; grouped prefill is off")
        _pf_group_on = False
if _mb_overlap not in ("0", "seq"):
    try:
        import greenlet as _greenlet
    except ImportError:
        print(" !! EXL3_MB_OVERLAP needs the greenlet package; micro-batch overlap is off")
        _mb_overlap = "0"
from .job import Job
from .filter import Filter
from concurrent.futures import ThreadPoolExecutor
from .sampler import Sampler
from .visualizer import CacheVisualizer
import time
import threading
from ..tokenizer import MMEmbedding
from ..util import profile_opt

class Generator:

    def __init__(
        self,
        model: Model,
        cache: Cache,
        tokenizer: Tokenizer,
        max_batch_size: int = 256,
        max_chunk_size: int = 2048,
        max_q_size: int = 8,
        draft_model: Model | None = None,
        draft_cache: Cache | None = None,
        num_draft_tokens: int | None = None,
        show_visualizer: bool = False,
        enable_defrag: bool = True,
        cpu_cache_size: int = 0,
        recurrent_cache_size: int = 4 * 1024**3,
        recurrent_checkpoint_interval: int = None,
        recurrent_checkpoint_interval_pp: int = 32768,
        ngram_match_min: int = 0,
        dynamic_draft_tokens: bool = False,
        draft_confidence: float = 0.4,
        record_draft_stats: bool = False,
        **kwargs
    ):
        """
        Initialize generator

        :param model:
            The model (loaded)

        :param cache:
            Paged cache

        :param tokenizer:
            Tokenizer

        :param max_batch_size:
            The maximum number of sequences to process in parallel. The generator will also limit this
            dynamically considering the available cache space.

        :param max_chunk_size:
            Maximum number of tokens to process in parallel during prefill (prompt ingestion). Should not
            exceed the model's max_input_len but can be lowered to trade off prompt speed for a shorter
            interruption to ongoing jobs when a new job is started.

        :param max_q_size:
            Maximum number of tokens to evaluate per sequence during generation. Leave this at the default
            (8) unless there's a good reason to increase it.

        :param draft_model:
            Draft model. Enables speculative decoding with draft, and must be specified along with
            draft_cache. Note that speculative decoding with many parallel jobs is likely not advantageous.

        :param draft_cache:
            Cache allocated for draft model. Must be same size as main cache.

        :param num_draft_tokens:
            Number of future tokens to draft. Default is 4 unless the draft model has a preference (e.g.
            from DFlash block size)

        :param ngram_match_min:
            Minimum number of tokens to match for n-gram draft (0 = disabled).

        :param dynamic_draft_tokens:
            Adapt the per-round draft length to the workload. The draft is cut using a drafter-provided
            confidence score, calibrated online against observed acceptance rates (see draft_confidence). A
            DFlash drafter still runs at its fixed diffusion block size and only the verified window shrinks;
            AR and MTP drafters stop the drafting loop itself early, saving one drafter forward per pruned
            position. The acceptance behavior of the surviving positions is unchanged. Has no effect on n-gram
            drafting, whose draft length already adapts through the match length.

        :param draft_confidence:
            Used with dynamic_draft_tokens and a draft model: target acceptance probability for drafted
            positions, evaluated against an online mapping from drafter confidence scores to observed
            acceptance rates. Scale-free and portable across model pairs. For DFlash (block produced at fixed
            cost) the block is cut at the first position whose estimated conditional acceptance drops below
            the target. For AR and MTP drafters (one forward per position, and a position only pays off if
            everything before it is accepted too) drafting stops when the running product of conditional
            estimates - the probability that the next position actually contributes a token - falls below the
            target. Lower values keep longer drafts; higher values truncate more aggressively. Ignored for
            n-gram drafting.

        :param record_draft_stats:
            Append (position, window, accepted) per verification round to job.draft_stats, for analysis.

        :param show_visualizer:
            Open window to render visualization of cache (for debug/demonstration purposes)

        :param enable_defrag:
            Defragment cache periodically

        :param cpu_cache_size:
            Size in bytes of a second-tier page cache in pinned system memory, 0 (default) to disable. Complete
            K/V pages evicted from the GPU cache are stored there and restored on prompt-cache hits instead of
            being recomputed by prefill. Not currently supported in tensor-parallel mode

        :param recurrent_cache_size:
            Size of recurrent cache, in bytes. Recurrent cache resides in system RAM. Default is 4 GB.
            Ignored if model doesn't use recurrent states

        :param recurrent_checkpoint_interval:
            Minimum number of tokens between recurrent checkpoints in model output and the tail end of
            the prompt. Must be a multiple of the page size. Model architecture determines default

        :param recurrent_checkpoint_interval_pp]:
            Minimum number of tokens between recurrent checkpoints during prompt ingestion. Must be a
            multiple of the page size. Default is 32768 tokens

        :param kwargs:
        """
        large_allocs_mmap()
        self._iter_t0 = None
        self._iter_n = 0
        self._iter_end = None
        if _watchdog_s > 0 or _heartbeat_s > 0:
            import threading
            threading.Thread(target = self._watchdog, name = "exl3-watchdog", daemon = True).start()


        self.model = model
        self.cache = cache
        self.tokenizer = tokenizer
        cfg = self.model.config
        self.padded_vocab_size = ((cfg.vocab_size + 31) // 32) * 32

        self._loop_adapter = getattr(model, "loop_adapter", None)
        self._think_start_token_id: int | None = None
        self._think_end_token_id: int | None = None
        self._im_start_token_id: int | None = None
        if self._loop_adapter is not None:
            lcfg = self._loop_adapter.cfg
            if lcfg.adaptive_think or lcfg.adaptive_post_think or lcfg.loop_cd_think_only:
                self._think_start_token_id = self._resolve_special_token_id(
                    "EXL3_LOOP_THINK_START_ID", "<think>"
                )
                self._think_end_token_id = self._resolve_special_token_id(
                    "EXL3_LOOP_THINK_END_ID", "</think>"
                )
                self._im_start_token_id = self._resolve_special_token_id(
                    None, "<|im_start|>"
                )

        # Paging
        self.pagetable = PageTable(self, cache)
        # A cache has exactly one owning generator. Record the takeover and refuse to iterate a superseded generator
        cache.owner_serial = getattr(cache, "owner_serial", 0) + 1
        self.cache_owner_serial = cache.owner_serial
        self.max_total_tokens = PAGE_SIZE * self.pagetable.max_pages
        self._cache_stats_memo = (None, None)

        # Draft model
        self.draft_model = draft_model
        self.draft_cache = draft_cache
        if draft_model:
            assert not ngram_match_min, \
                "Cannot use both draft model and n-gram draft."
            assert draft_cache is not None, \
                "Must supply cache for draft model"
            assert draft_cache.max_num_tokens == cache.max_num_tokens, \
                "Cache and draft cache must be same size"
            assert not draft_model.caps.get("recurrent_states"), \
                "Speculative decoding with recurrent draft model not supported."
            if num_draft_tokens:
                self.num_draft_tokens = num_draft_tokens
            else:
                self.num_draft_tokens = draft_model.caps.get("default_draft_size", 4)
        elif ngram_match_min:
            self.num_draft_tokens = num_draft_tokens if num_draft_tokens is not None else 4
        else:
            self.num_draft_tokens = 0

        self.ngram_match_min = ngram_match_min

        # Prompt lookup beside an MTP drafter (EXL3_MTP_LOOKUP=N): when the last N+ tokens occurred earlier in
        # the context, a round drafts the continuation of that earlier copy (up to EXL3_MTP_LOOKUP_MAX tokens,
        # bounded by the cache's recurrent rollback history) instead of running the MTP layer. Verification is
        # unchanged, so the output is too; only rounds with a longer continuation than the MTP window use it
        self.mtp_lookup_min = 0
        self.mtp_lookup_max = 0
        if draft_model is not None and draft_model.caps.get("mtp_draft", False):
            self.mtp_lookup_min = int(os.environ.get("EXL3_MTP_LOOKUP", 0))
            if self.mtp_lookup_min > 0:
                self.mtp_lookup_max = int(os.environ.get("EXL3_MTP_LOOKUP_MAX", 5))
                if cache.max_history > 0:
                    self.mtp_lookup_max = min(self.mtp_lookup_max, cache.max_history)
                if self.mtp_lookup_max <= self.num_draft_tokens:
                    self.mtp_lookup_min = self.mtp_lookup_max = 0
        self.mtp_lookup_minlen = int(os.environ.get("EXL3_MTP_LOOKUP_MINLEN", self.num_draft_tokens + 1))
        self.draft_headroom = max(self.num_draft_tokens, self.mtp_lookup_max)
        self._lookup_round = None
        self._lookup_len = 0
        self._carry_round = None
        self._batch_lookup = None
        self.lookup_stats = [0, 0, 0]   # rounds, drafted, accepted
        # Self-tuning match threshold: a lookup round that loses more than half its draft raises the
        # suffix length a match needs by 2, a fully accepted one lowers it by 1 (never below mtp_lookup_min).
        # Spurious short matches in free text then stop drafting while long copies (code edits) keep it
        self.lookup_thresh = self.mtp_lookup_min
        self.dynamic_draft = dynamic_draft_tokens and self.num_draft_tokens > 0
        self.record_draft_stats = record_draft_stats
        max_q_size = max(self.draft_headroom + 1, max_q_size)

        # Chunking/partitioning
        self.max_batch_size = max_batch_size
        self.max_chunk_size = max_chunk_size
        self._prefill_debt = 0.0
        self._pf_group = None

        # Job queues
        self.job_serial = 0
        self.pending_jobs = []
        self.active_jobs = []

        # Filter threads
        self.filter_pool = ThreadPoolExecutor(max_workers = 16)
        self.filter_queue = []

        # Pinned staging buffer for batched token readback in iterate_gen
        self.sample_pinned = None
        self.staging_buffers = {}

        # Buffers. Pinned: the draft input ids upload non-blocking from here every round (and
        # the DFlash2 selector reads its anchor from the same view), the drafted ids come back
        # into draft_ids_pinned
        if draft_model or ngram_match_min:
            self.draft_input_ids_pinned = torch.empty(
                (max_batch_size, 1),
                dtype = torch.long,
                pin_memory = True
            )
            self.draft_ids_pinned = torch.empty(
                (max_batch_size, self.num_draft_tokens),
                dtype = torch.long,
                pin_memory = True
            )

        # CPU page cache tier
        self.cpu_page_cache = None
        if cpu_cache_size:
            tier_caches = [cache] + ([draft_cache] if draft_cache is not None else [])
            self.cpu_page_cache = CPUPageCache(tier_caches, cpu_cache_size)
            self.cpu_page_cache.attach(self.pagetable)
            self.pagetable.cpu_tier = self.cpu_page_cache

        # Visualizer
        if show_visualizer:
            self.visualizer = CacheVisualizer(self.pagetable.max_pages)
        else:
            self.visualizer = None

        # Defrag
        self.enable_defrag = enable_defrag

        # Recurrent cache
        self.recurrent_cache_size = recurrent_cache_size
        if self.model.caps.get("recurrent_states"):
            self.recurrent_cache = RecurrentCache(self.model, recurrent_cache_size)
            self.recurrent_cache.pagetable = self.pagetable
            # The new page table owns every page, so every state slot is ours too
            cache.reset_states()
            # Limit batch size if cache has recurrent states
            self.max_batch_size = min(self.max_batch_size, cache.num_slots)
        else:
            self.recurrent_cache = None
        if recurrent_checkpoint_interval is None:
            recurrent_checkpoint_interval = model.caps.get("default_recurrent_checkpoint_interval", 2048)

        assert recurrent_checkpoint_interval % PAGE_SIZE == 0 and recurrent_checkpoint_interval % PAGE_SIZE == 0, \
            "checkpoint interval must be a multiple of the page size (256)"
        def ceil_span(a, b):
            return (a + b - 1) // b * b
        recurrent_checkpoint_interval = recurrent_checkpoint_interval
        self.recurrent_checkpoint_interval = recurrent_checkpoint_interval
        self.recurrent_checkpoint_interval_pp = ceil_span(recurrent_checkpoint_interval_pp, self.max_chunk_size)

        # Drafting mode
        if draft_model is not None and draft_model.caps.get("attach_target"):
            draft_model.attach_to(model)
        self.dflash_draft = self.draft_model is not None and self.draft_model.caps.get("dflash_draft", False)
        self.mtp_draft = self.draft_model is not None and self.draft_model.caps.get("mtp_draft", False)

        # Confidence-calibrated draft truncation (draft model + dynamic draft, any mode). For
        # DFlash the fixed-size drafted block is truncated before verification; for AR draft
        # models and MTP the drafting loop itself stops early, saving drafter forwards. Modes
        # whose TP lm_head path returns only the argmax simply never export confidence values,
        # leaving the calibrator inert
        self.draft_calibrator = None
        self._draft_conf_round = None
        if (self.dynamic_draft or (self.mtp_draft and _mtp_coupled_conf)) and self.draft_model is not None:
            if self.mtp_draft and _mtp_coupled_conf:
                self.draft_calibrator = DraftConfidenceCalibrator(_mtp_conf_target, bin_width = _mtp_conf_bin)
            else:
                self.draft_calibrator = DraftConfidenceCalibrator(draft_confidence)

        # Throughput-optimal verification window for block (DFlash) drafters, unless the confidence
        # calibrator already manages the window
        self.adaptive_window = None
        if self.dflash_draft and self.draft_calibrator is None and self.num_draft_tokens > 3:
            self.adaptive_window = AdaptiveWindow(self.num_draft_tokens)


    def num_remaining_jobs(self):
        return len(self.pending_jobs) + len(self.active_jobs)

    def num_active_jobs(self):
        return len(self.active_jobs)

    def num_pending_jobs(self):
        return len(self.pending_jobs)

    def get_cache_stats(self) -> dict:
        """
        Snapshot of cache occupancy and prompt-cache efficiency, intended for status displays.

        Returns a dict with:
            page_size: tokens per page
            max_tokens: total cache capacity, in tokens
            used_tokens: tokens in pages referenced by active jobs
            cached_tokens: tokens in complete pages that a later or concurrent job could actually reuse: every
                page on an unbroken chain down to a root, whether or not an active job currently references it.
                Complete pages whose ancestors were evicted (orphans) don't count, since a prefix match walks
                the chain from the root
            free_tokens: tokens in unreferenced pages holding no reusable content
            tier_cached_tokens: reusable tokens held only in the system-memory tier (sysmem K/V cache), by the
                same chain rule; 0 without a tier
            tier_max_tokens: capacity of the system-memory tier, 0 without one
            alloc_pages: cumulative pages claimed by started jobs
            alloc_cached_pages: cumulative pages of those that were reused from the prompt cache
            alloc_tier_pages: of those, pages restored from the system-memory tier
            hit_rate: alloc_cached_pages / alloc_pages, or None before any job has started
            tier_hit_rate: alloc_tier_pages / alloc_pages, the part of hit_rate served from the system-memory
                tier, or None before any job has started
            active_jobs, pending_jobs: current job counts

        The chain walk is memoized on a signature of the page tables, so repeated calls between changes are
        cheap.
        """
        pt = self.pagetable
        tier = pt.cpu_tier

        # The chain walk is linear in the number of pages, which can be large with a big system-memory
        # tier, so it only reruns when something that can change the outcome has moved
        signature = (
            len(pt.referenced_pages),
            len(pt.unreferenced_pages),
            sum(1 for h in pt.referenced_pages if is_content_hash(h)),
            pt.metrics["alloc_pages"],
            pt.metrics["evictions"],
            pt.last_defrag_serial,
            len(tier) if tier is not None else 0,
            (tier.metrics["pushes"], tier.metrics["evictions"]) if tier is not None else None,
        )
        memo_signature, memo = self._cache_stats_memo
        if signature == memo_signature:
            return {**memo, "active_jobs": len(self.active_jobs), "pending_jobs": len(self.pending_jobs)}

        # prev-hash links of every complete page, per tier
        gpu_links = {}
        for pages in (pt.referenced_pages, pt.unreferenced_pages):
            for h, page in pages.items():
                if is_content_hash(h):
                    gpu_links[h] = page.prev_hash
        tier_links = {h: e["prev_hash"] for h, e in tier.entries.items()} if tier is not None else {}

        # A page is reusable when its whole chain is present in either tier
        resumable = {}
        def is_resumable(h):
            chain = []
            while h is not None and h not in resumable:
                chain.append(h)
                if h in gpu_links:
                    h = gpu_links[h]
                elif h in tier_links:
                    h = tier_links[h]
                else:
                    resumable[h] = False
                    break
            result = True if h is None else resumable[h]
            for c in chain:
                resumable[c] = result
            return result

        cached = sum(1 for h in gpu_links if is_resumable(h))
        tier_cached = sum(1 for h in tier_links if h not in gpu_links and is_resumable(h))
        used = len(pt.referenced_pages)
        free = sum(1 for h in pt.unreferenced_pages if not is_content_hash(h))
        alloc = pt.metrics["alloc_pages"]
        alloc_cached = pt.metrics["alloc_cached_pages"]
        alloc_tier = pt.metrics["alloc_tier_pages"]
        stats = {
            "page_size": PAGE_SIZE,
            "max_tokens": pt.max_pages * PAGE_SIZE,
            "used_tokens": used * PAGE_SIZE,
            "cached_tokens": cached * PAGE_SIZE,
            "free_tokens": free * PAGE_SIZE,
            "tier_cached_tokens": tier_cached * PAGE_SIZE,
            "tier_max_tokens": tier.max_slots * PAGE_SIZE if tier is not None else 0,
            "alloc_pages": alloc,
            "alloc_cached_pages": alloc_cached,
            "alloc_tier_pages": alloc_tier,
            "hit_rate": alloc_cached / alloc if alloc else None,
            "tier_hit_rate": alloc_tier / alloc if alloc else None,
            "active_jobs": len(self.active_jobs),
            "pending_jobs": len(self.pending_jobs),
        }
        self._cache_stats_memo = (signature, stats)
        return stats


    def clear_queue(self):
        """
        Abort all active and pending jobs
        """

        num_jobs = self.num_remaining_jobs()
        for job in self.active_jobs + self.pending_jobs:
            job.deallocate_pages()
        self.active_jobs.clear()
        self.pending_jobs.clear()
        if num_jobs and not self.num_remaining_jobs():
            self.on_queue_drained()


    def enqueue(
        self,
        job: Job | list[Job]
    ) -> int | list[int]:
        """
        Adds a job or list of jobs to the queue.

        Each job is prepared against this generator before it is appended to the pending queue. Preparation assigns
        the current job_serial, hashes prompt pages for later cache lookup, and validates that the request can fit
        the configured cache and batch limits. The serial is then incremented and returned to the caller; it is also
        included in started, prefill and streaming result dictionaries so clients can correlate events with the
        logical request. Requeued jobs keep their original serial number internally so a long generation still
        appears as one stream.

        returns:
            int: (List of) unique serial number(s) for job(s)
        """

        if isinstance(job, list):
            serials = []
            for j in job:
                serials.append(self.enqueue(j))
            return serials

        job.prepare_for_queue(self, self.job_serial)
        self.job_serial += 1
        self.pending_jobs.append(job)
        return job.serial_number


    def cancel(
        self,
        job: Job
    ):
        """
        Cancel a single pending or active job.

        Pending jobs are removed before they ever allocate cache pages. Active jobs first release their page
        references and recurrent state, then leave active_jobs so future iterations stop sampling them. If the
        cancellation drains the generator completely, the page table is defragmented immediately because no active
        block tables still depend on the current physical page ordering.
        """

        num_jobs = self.num_remaining_jobs()

        if job in self.pending_jobs:
            self.pending_jobs.remove(job)
        elif job in self.active_jobs:
            job.deallocate_pages()
            self.active_jobs.remove(job)
        if num_jobs and not self.num_remaining_jobs():
            self.on_queue_drained()


    @torch.inference_mode
    def iterate(self) -> list[dict]:
        self._iter_t0 = time.time()
        self._iter_n += 1
        # Backstop for the watchdog thread: a hung GPU stream can block the generator thread inside a call that
        # holds the GIL (a pageable host-to-device copy), and then the Python thread never runs; one hang was
        # noticed 1178 s in instead of 300. faulthandler's timer is a C thread: 30 s after the Python watchdog
        # should have fired, it dumps every thread's stack and exits with status 1 without needing the GIL
        if _watchdog_s > 0:
            faulthandler.dump_traceback_later(_watchdog_s + 30, exit = True)
        try:
            return self._iterate()
        finally:
            self._iter_t0 = None
            self._iter_end = time.time()
            if _watchdog_s > 0:
                faulthandler.cancel_dump_traceback_later()


    def _iterate(self) -> list[dict]:
        """
        Performs inference on available jobs.

        :return:
            List of dicts:

            # Job has started
            {
                "job": Job  - reference to job
                "stage": "started"
                "identifier":  - optional identifier
                "serial": int  - job serial number
                "eos": bool  - always False at this stage
            }

            # Prefill is underway
            {
                "job": Job  - reference to job
                "stage": "prefill"
                "curr_progress": int  - prompt tokens ingested so far
                "max_progress": int  - total prompt tokens to ingest
                "identifier":  - optional identifier
                "serial": int   - job serial number
                "eos": bool  - always False at this stage
            }

            # Generation is underway
            {
                "job": Job  - reference to job
                "stage": "streaming"
                "identifier":  - optional identifier
                "serial": int   - job serial number
                "eos": bool  - True if stop condition has been met

                optional, if eos:
                    "eos_reason":  - one of:
                        "stop_token"  (stop token was reached)
                        "stop_string"  (stop string was completed)
                        "max_new_tokens"  (max_new_tokens reached)
                        "end_filter"  (filter reached end state with eos_after_completed = True)
                        "loop_detected"  (loop detection triggered)
                    optional, if "eos_reason" == "stop_token":
                        "eos_triggering_token_id": int
                        "eos_triggering_token_str": str
                    optional, if "eos_reason" == "stop_string":
                        "eos_triggering_string": str
                    "full_completion": str  - full text completion
                    "new_tokens": int  - number of tokens generated
                    "time_enqueued": float  - time from job was enqueued until it started, in seconds
                    "time_prefill": float  - time to first token, in seconds
                    "time_generate": float  - time to last token, in seconds
                    optional, if SD enabled:
                        "accepted_draft_tokens": int
                        "rejected_draft_tokens": int

                "text": str  - streamed text output. Does not include prefix from healed token, or stop string
                "token_ids": torch.Tensor  - output tokens, shape (1, n)
                "token_probs": torch.Tensor  - last sampling probability of output tokens, shape (1, n)
                "top_k_tokens": torch.Tensor  - shape (1, n, k)
                "top_k_probs": torch.Tensor  - shape (1, n, k)
                "logits": torch.Tensor  - shape (1, n, vocab_size)
            }
        """

        assert self.cache.initialized, \
            "Cache tensors were never allocated. Construct the Cache BEFORE calling model.load()"
        owner_serial = getattr(self.cache, "owner_serial", None)
        if owner_serial is not None and owner_serial != getattr(self, "cache_owner_serial", owner_serial):
            # Superseded: drop every job without touching the cache (the new owner may already have
            # reused these pages and state slots) and refuse to run
            self.pending_jobs.clear()
            self.active_jobs.clear()
            raise RuntimeError(
                "This Generator no longer owns its Cache: a newer Generator was created over the same "
                "Cache. Close or discard the old Generator before creating a new one."
            )
        assert self.draft_cache is None or self.draft_cache.initialized, \
            "Draft cache tensors were never allocated. Construct the draft Cache BEFORE calling draft_model.load()"

        # Dynamic expert placement: advance any async swap sweep in the background (0 ms stall
        # while H2D/D2H transfers are in flight, brief step-boundary commit when ready) or kick
        # off a new sweep when pending (EXL3_MOE_CPU_SWAP_MIDSTREAM=0: between generations only)
        ip = self.model.config.infer_params
        if _swap_midstream and self.active_jobs and (
                getattr(ip, "moe_cpu_swap_pending", False) or
                getattr(ip, "_moe_async_swap", None) is not None):
            from ..modules.block_sparse_mlp_cpu import step_async_swap_sweep
            with torch.inference_mode():
                step_async_swap_sweep(
                    ip,
                    budget = int(os.environ.get("EXL3_MOE_CPU_SWAP_MIDSTREAM_MAX", 96)),
                    learn = False,
                )

        results = []
        self.iterate_start_jobs(results)

        # Perform one round of prefill. While other jobs decode, a prefill round (one chunk per job, seconds at a
        # long context) is followed by decode-only rounds for EXL3_DECODE_SHARE times its duration, so a long
        # prompt slows the decoding jobs down instead of holding them at one token per chunk. A prompt whose
        # remainder fits one chunk is read at once, also during those rounds
        decoding = _decode_share > 0 and any(job.is_prefill_done() for job in self.active_jobs)
        prefilling = [job for job in self.active_jobs if not job.is_prefill_done()]
        t_dec = None
        deferred = ()
        if decoding and prefilling and self._prefill_debt > 0:
            t_dec = time.perf_counter()
            deferred = [job for job in prefilling if job.prefill_remaining() > self.max_chunk_size]
        t_pf = time.perf_counter()
        pf_jobs = [job for job in list(self.active_jobs) if job not in deferred]
        group = self._prefill_group_select(pf_jobs) if _pf_group_on else []
        for job in pf_jobs:
            if job in group:
                continue
            try:
                job.prefill(results)
            except Exception as e:
                self.reap_failed_job(job, e, results)
        if group:
            self._prefill_grouped(group, results)
        if decoding and len(prefilling) > len(deferred):
            cuda_sync_active()
            dt = time.perf_counter() - t_pf
            if t_dec is None:
                self._prefill_debt = dt * _decode_share
            else:
                t_dec += dt
        elif t_dec is None:
            self._prefill_debt = 0.0

        # Recurrent checkpoints
        if self.recurrent_cache is not None:
            self.recurrent_checkpoint()

        # Generation with draft model
        if self.draft_model:
            if self.dflash_draft:
                draft_tokens = self.iterate_draftmodel_dflash_gen(results)
                self.iterate_gen(results, draft_tokens)
            elif self.mtp_draft:
                for job in self.active_jobs:
                    job.coupled_base = None
                self._carry_round = None
                self._batch_lookup = None
                draft_tokens = self.iterate_mtp_lookup() if self.mtp_lookup_min else None
                if draft_tokens is None:
                    draft_tokens = self.iterate_draftmodel_mtp_gen(results)
                    if _mtp_lookup_batch and self.mtp_lookup_min:
                        draft_tokens = self.iterate_mtp_lookup_batch(draft_tokens)
                self.iterate_gen(results, draft_tokens)
                self._lookup_round = None
                self._carry_round = None
                self._batch_lookup = None
            else:
                draft_tokens = self.iterate_draftmodel_gen(results)
                self.iterate_gen(results, draft_tokens)

        # Generation with n-gram draft
        elif self.ngram_match_min:
            draft_tokens = self.iterate_ngram_gen(results)
            self.iterate_gen(results, draft_tokens)

        # Regular generation
        else:
            self.iterate_gen(results)

        # Visualization
        if self.visualizer:
            self.update_visualizer()

        if t_dec is not None:
            self._prefill_debt -= time.perf_counter() - t_dec

        # Finished iteration
        return results


    def _watchdog(self):
        import faulthandler, sys, time as _time
        period = min(x for x in (30.0, _watchdog_s / 4 if _watchdog_s > 0 else 30.0, _heartbeat_s or 30.0) if x > 0)
        last_hb = _time.time()
        hb_iter = 0
        while True:
            _time.sleep(period)
            now = _time.time()
            t0 = self._iter_t0
            if _watchdog_s > 0 and t0 is not None and now - t0 > _watchdog_s:
                print(f" !! exllamav3 watchdog: one generator iteration has run for {now - t0:.0f} s "
                      f"(EXL3_WATCHDOG_S={_watchdog_s:.0f}); dumping stacks and exiting", file = sys.stderr, flush = True)
                faulthandler.dump_traceback(file = sys.stderr, all_threads = True)
                sys.stderr.flush()
                os._exit(70)
            if _heartbeat_s > 0 and now - last_hb >= _heartbeat_s:
                try:
                    self._heartbeat(now, t0, now - last_hb, self._iter_n - hb_iter, sys.stderr)
                except Exception as e:
                    print(f" -- heartbeat failed: {e!r}", file = sys.stderr, flush = True)
                last_hb = now
                hb_iter = self._iter_n


    def _heartbeat(self, now, t0, span, iters, out):
        active = list(self.active_jobs)
        pending = list(self.pending_jobs)
        if not active and not pending:
            return
        jobs = []
        for job in active:
            seq = job.sequences[0] if job.sequences else None
            tag = f"#{job.serial_number}"
            if job.identifier is not None:
                tag += f"/{job.identifier}"
            if seq is not None and not job.is_prefill_done():
                jobs.append(f"{tag} prefill {seq.kv_position}/{len(seq.sequence_ids) - 1}")
            else:
                jobs.append(f"{tag} gen {job.new_tokens}")
        running = f"current {now - t0:.0f} s" if t0 is not None else \
            (f"idle {now - self._iter_end:.0f} s" if self._iter_end is not None else "idle")
        print(f" -- heartbeat: {iters} iterations in {span:.0f} s ({running}), active {len(active)}, "
              f"pending {len(pending)}: " + ", ".join(jobs), file = out, flush = True)


    @torch.inference_mode()
    def on_queue_drained(self):
        """
        Idle-transition housekeeping: drop recurrent checkpoints stranded by KV eviction, then defragment the
        page table (both need/prefer a moment with no active block tables), and return whatever host memory
        glibc is retaining from stash/offload churn (issue #277) — sub-threshold residue would otherwise sit
        in the arenas for the whole idle period.
        """
        if self.recurrent_cache is not None:
            self.recurrent_cache.prune_stranded()
        self.pagetable.defrag()
        # Dynamic expert placement: flush any in-flight async swap first, then apply any
        # pending sweep with the full budget (between generations, placement persisted)
        from ..modules.block_sparse_mlp_cpu import step_async_swap_sweep, run_pending_swap_sweeps
        ip = self.model.config.infer_params
        if getattr(ip, "_moe_async_swap", None) is not None:
            step_async_swap_sweep(ip, sync = True)
        run_pending_swap_sweeps(ip)
        malloc_trim()


    def recurrent_checkpoint(self):
        for job in self.active_jobs:
            job.maybe_stash_recurrent(self.recurrent_cache)


    def update_visualizer(self):
        chains = []
        for job in self.active_jobs:
            for seq in job.sequences:
                idx = job.serial_number
                chain = [page.page_index for page in seq.allocated_pages]
                chains.append((idx, chain))
        usage = [0] * self.pagetable.max_pages
        for page in self.pagetable.all_pages:
            usage[page.page_index] = page.kv_position / PAGE_SIZE
        self.visualizer.update(chains, usage)


    def iterate_draftmodel_gen(self, results: list):

        self._draft_conf_round = None

        # Get shape of active batch
        batch_size = 0
        max_seq_len = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            max_seq_len = max(max_seq_len, job.get_max_seq_len() + self.num_draft_tokens + 1)
            batch_size += 1
        if batch_size == 0:
            return None

        # Create block index table for batch
        max_pages_batch = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        # Pinned staging (as iterate_gen), so the uploads are stream-ordered instead of blocking
        # pageable copies; the draft's own buffers, since the target's are still in flight
        max_pages_batch = (max_pages_batch + 15) // 16 * 16
        block_index = self._staging("draft_block_index", batch_size, max_pages_batch)
        block_index.zero_()
        cache_seqlens = self._staging("draft_cache_seqlens", batch_size)
        batch = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            for seq in job.sequences:
                seq_block_index = seq.block_index_tensor[:, :max_pages_batch]
                block_index[batch:batch+1, :seq_block_index.shape[-1]].copy_(seq_block_index)
                cache_seqlens[batch] = seq.kv_position
                batch += 1

        # Indexed embeddings not supported when drafting
        # TODO: Allow multimodal draft model, perhaps with dummy embeddings?
        for job in self.active_jobs:
            assert not job.embeddings, \
                "MM embeddings not supported while using draft model."

        # Collect input IDs
        input_ids_list = []
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            if job.time_first_token is None:
                cuda_sync_active()
                job.time_first_token = time.time()
            job_ids = job.get_input_ids_list()
            input_ids_list += job_ids
        batch_ids = self.draft_input_ids_pinned[:batch_size, :]
        batch_ids.copy_(torch.cat(input_ids_list, dim = 0))

        # Greedy sample batched draft tokens. With a confidence calibrator, drafting stops early
        window = self.num_draft_tokens
        cal = self.draft_calibrator
        conf_cols = []
        reach = None
        for idx in range(window):
            batch_logits = self.draft_model.forward(
                input_ids = batch_ids,
                params = {
                    "attn_mode": "flash_attn",
                    "block_table": block_index,
                    "cache": self.draft_cache,
                    "cache_seqlens": cache_seqlens,
                }
            )
            if cal is not None:
                conf, new_ids = torch.max(batch_logits, dim = -1)
            else:
                new_ids = torch.argmax(batch_logits, dim = -1)
            batch_ids.copy_(new_ids)
            self.draft_ids_pinned[:batch_size, idx:idx+1].copy_(batch_ids)
            cache_seqlens += 1
            if cal is not None:
                c = conf.float().cpu()
                conf_cols.append(c)
                est = [cal.estimate(v) for v in c.view(-1).tolist()]
                reach = est if reach is None else [r * e for r, e in zip(reach, est)]
                if idx + 1 < window and max(reach) < cal.confidence:
                    window = idx + 1
                    break

        self.draft_model.prefill(
            input_ids = batch_ids,
            params = {
                "attn_mode": "flash_attn",
                "block_table": block_index,
                "cache": self.draft_cache,
                "cache_seqlens": cache_seqlens
            }
        )

        if conf_cols:
            self._draft_conf_round = {
                "ids": self.draft_ids_pinned[:batch_size, :window],
                "conf": torch.cat(conf_cols, dim = 1),
                "window": window,
            }

        return self.draft_ids_pinned[:, :window]


    def _gdn_replay_cap(self) -> int:
        c = getattr(self, "cache", None)
        if c is None or not hasattr(c, "get_all_recurrent_layers"):
            return 0
        caps = [
            getattr(l, "replay_slots_cap", 0)
            for l in c.get_all_recurrent_layers().values()
            if getattr(l, "replay_slots_cap", 0) > 0
        ]
        return min(caps) if caps else 0


    def iterate_draftmodel_mtp_gen(self, results: list):

        self._draft_conf_round = None

        # Get shape of active batch
        batch_size = 0
        max_seq_len = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            max_seq_len = max(max_seq_len, job.get_max_seq_len() + self.num_draft_tokens + 1)
            batch_size += 1
        if batch_size == 0:
            return None

        # Create block index table for batch
        max_pages_batch = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        # Pinned staging (as iterate_gen), so the uploads are stream-ordered instead of blocking
        # pageable copies; the draft's own buffers, since the target's are still in flight
        max_pages_batch = (max_pages_batch + 15) // 16 * 16
        block_index = self._staging("draft_block_index", batch_size, max_pages_batch)
        block_index.zero_()
        cache_seqlens = self._staging("draft_cache_seqlens", batch_size)
        batch = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            for seq in job.sequences:
                seq_block_index = seq.block_index_tensor[:, :max_pages_batch]
                block_index[batch:batch+1, :seq_block_index.shape[-1]].copy_(seq_block_index)
                cache_seqlens[batch] = seq.kv_position
                batch += 1

        # Collect input IDs
        input_ids_list = []
        mtp_hidden_list = []
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            assert len(job.sequences) == 1, "Qwen3.5 MTP drafting does not currently support CFG/multi-sequence jobs"
            if job.mtp_last_hidden is None:
                # A one-token prompt has no token to prefill before the generation input.
                # Run one normal target step first; iterate_gen() will initialize MTP state.
                return None
            if job.time_first_token is None:
                cuda_sync_active()
                job.time_first_token = time.time()
            job_ids = job.get_input_ids_list()
            input_ids_list += job_ids
            mtp_hidden_list.append(job.mtp_last_hidden)
        temp_hidden = torch.cat(mtp_hidden_list, dim = 0)
        window = self.num_draft_tokens
        replay_cap = self._gdn_replay_cap()
        if (_mtp_batch_off_min and batch_size >= _mtp_batch_off_min) or (replay_cap and batch_size > replay_cap):
            self._carry_round = temp_hidden
            return None
        if _mtp_batch_min and batch_size >= _mtp_batch_min:
            if _mtp_batch_drafts <= 0:
                self._carry_round = temp_hidden
                return None
            window = min(window, _mtp_batch_drafts)
        batch_ids = self.draft_input_ids_pinned[:batch_size, :]
        batch_ids.copy_(torch.cat(input_ids_list, dim = 0))

        # Greedy sample batched draft tokens. As in iterate_draftmodel_gen, drafting stops once
        # every row's running product of estimated conditional acceptance probabilities falls
        # below the confidence target, keeping the first low-confidence token as the label probe
        cal = self.draft_calibrator if (not _mtp_coupled_conf or batch_size == 1) else None
        conf_cols = []
        reach = None

        # Gumbel-coupled drafting (EXL3_MTP_COUPLED, default on): a single job whose verification window is
        # presampled draws the round's noise seed now, and the MTP samples every draft position with the job's own
        # sampler and the noise the target will use at that position (Job.coupled_seed). The target's samples are
        # untouched, so the output distribution is exact; the draft just agrees with them far more often under
        # temperature sampling than a greedy draft does
        couple = None
        if _mtp_coupled and batch_size == 1 and (cal is None or _mtp_coupled_conf):
            couple = next(job for job in self.active_jobs if job.is_prefill_done())
            if couple.can_presample_window():
                couple.coupled_base = couple.rng.randint(0, (1<<32) - 1)
            else:
                couple = None

        emb_mod = self.model.modules[0] if not self.model.loaded_tp else None
        gpu_draft_loop = (
            (cal is None or _mtp_coupled_conf)
            and emb_mod is not None
            and getattr(emb_mod, "device", None) is not None
            and emb_mod.device.type == "cuda"
        )
        if gpu_draft_loop:
            dev = temp_hidden.device
            batch_ids_cur = batch_ids.to(dev, non_blocking = True)
            block_index_cur = block_index.to(dev, non_blocking = True)
            seqlens_cur = cache_seqlens.to(dev, non_blocking = True)
            seqlens_cpu_cur = cache_seqlens.clone() if _mtp_no_sync else None
            draft_ids_gpu = torch.empty((batch_size, window), dtype = batch_ids.dtype, device = dev)
        else:
            batch_ids_cur = batch_ids
            block_index_cur = block_index
            seqlens_cur = cache_seqlens
            seqlens_cpu_cur = None
            draft_ids_gpu = None

        t_mtp0 = time.perf_counter() if _mtp_prof else 0.0
        last_conf_gpu = None
        use_mtp_graph = _mtp_graph and hasattr(self.draft_model, "step_graphed")
        steps_run = 0

        mtp_ad = getattr(self.draft_model, "mtp_adapter", None)
        mtp_ad_active = True
        mtp_ad_row_scale = None
        if mtp_ad is not None and mtp_ad.cfg.t2_only and self._loop_adapter is not None:
            row_is_t2 = [
                (seq.loop_passes or self._loop_adapter.cfg.num_passes) >= 2
                for job in self.active_jobs if job.is_prefill_done()
                for seq in job.sequences
            ]
            if not any(row_is_t2):
                mtp_ad_active = False
            elif not all(row_is_t2):
                mtp_ad_row_scale = torch.tensor(
                    [1.0 if flag else 0.0 for flag in row_is_t2],
                    dtype = torch.float32,
                    device = temp_hidden.device,
                )

        for idx in range(window):
            steps_run += 1
            params = {
                "target_hidden": temp_hidden,
                "attn_mode": "flash_attn",
                "block_table": block_index_cur,
                "cache": self.draft_cache,
                "cache_seqlens": seqlens_cur,
                "pinned_staging": not gpu_draft_loop,
                "mtp_step_idx": idx,
            }
            if mtp_ad is not None:
                params["mtp_adapter_active"] = mtp_ad_active
                if mtp_ad_row_scale is not None:
                    params["mtp_adapter_row_scale"] = mtp_ad_row_scale
            if seqlens_cpu_cur is not None:
                params["dev_cache"] = {
                    (id(seqlens_cur), "cpu"): (seqlens_cur, seqlens_cpu_cur),
                    (id(seqlens_cur), torch.device("cpu")): (seqlens_cur, seqlens_cpu_cur),
                }
            if cal is not None:
                params["export_draft_conf"] = True
            if couple is not None:
                params["draft_sample"] = lambda logits, i = idx: couple.coupled_sample(logits, i)
            graphed_res = self.draft_model.step_graphed(batch_ids_cur, params) if use_mtp_graph else None
            if graphed_res is not None:
                batch_state, new_ids = graphed_res
            else:
                batch_state = self.draft_model.forward(batch_ids_cur, params)
                lm_head = self.model.modules[self.model.logit_layer_idx]
                batch_state = lm_head.prepare_for_device(batch_state, params)
                new_ids = self.draft_model.sample_from_state(batch_state, params)
            draft_conf = params.get("draft_conf")
            if gpu_draft_loop:
                draft_ids_gpu[:, idx:idx+1] = new_ids
                batch_ids_cur = new_ids
                seqlens_cur = seqlens_cur + 1
                if seqlens_cpu_cur is not None:
                    seqlens_cpu_cur = seqlens_cpu_cur + 1
            else:
                coalesce_conf = _mtp_no_sync and cal is not None and draft_conf is not None and (idx + 1 < window)
                batch_ids.copy_(new_ids, non_blocking = coalesce_conf)
                cache_seqlens += 1
            temp_hidden = batch_state
            if cal is not None and draft_conf is not None:
                if _mtp_no_sync and idx + 1 == window:
                    last_conf_gpu = draft_conf.float()
                    if not gpu_draft_loop:
                        self.draft_ids_pinned[:batch_size, idx:idx+1].copy_(batch_ids)
                else:
                    c = draft_conf.float().cpu()
                    if not gpu_draft_loop:
                        self.draft_ids_pinned[:batch_size, idx:idx+1].copy_(batch_ids)
                    conf_cols.append(c)
                    est = [cal.estimate(v) for v in c.view(-1).tolist()]
                    reach = est if reach is None else [r * e for r, e in zip(reach, est)]
                    if idx + 1 < window and max(reach) < cal.confidence:
                        window = idx + 1
                        break
            elif not gpu_draft_loop:
                self.draft_ids_pinned[:batch_size, idx:idx+1].copy_(batch_ids)

        if gpu_draft_loop:
            self.draft_ids_pinned[:batch_size, :window].copy_(draft_ids_gpu[:, :window])
        if last_conf_gpu is not None:
            conf_cols.append(last_conf_gpu.cpu())

        if conf_cols and len(conf_cols) == window:
            self._draft_conf_round = {
                "ids": self.draft_ids_pinned[:batch_size, :window].clone(),
                "conf": torch.cat(conf_cols, dim = 1),
                "window": window,
            }

        if _mtp_prof:
            dt_ms = (time.perf_counter() - t_mtp0) * 1000.0
            recs = getattr(self, "_mtp_prof_recs", None)
            if recs is None:
                recs = self._mtp_prof_recs = []
            recs.append((dt_ms, steps_run))
            if len(recs) >= 128:
                vals = sorted(d for d, _ in recs)
                mean_ms = sum(vals) / len(vals)
                mean_k = sum(s for _, s in recs) / len(recs)
                print(
                    f" -- mtp prof ({len(recs)} rounds, bsz={batch_size}): "
                    f"med {vals[len(vals) // 2]:.2f} ms mean {mean_ms:.2f} ms p90 {vals[int(len(vals) * 0.9)]:.2f} ms | "
                    f"avg_steps {mean_k:.2f}",
                    flush = True,
                )
                self._mtp_prof_recs = []

        return self.draft_ids_pinned[:, :window]


    def iterate_mtp_lookup(self):
        """
        Prompt-lookup draft for an MTP generator (see mtp_lookup_min): the continuation of the longest earlier
        occurrence of the current suffix, when it is longer than the MTP window. Single-sequence batches only.
        Records the MTP carry state, since the MTP layer does not run this round and its K/V for the accepted
        positions must be written after verification.
        """
        self._lookup_round = None
        jobs = [job for job in self.active_jobs if job.is_prefill_done()]
        if len(jobs) != 1 or len(jobs[0].sequences) != 1:
            return None
        job = jobs[0]
        if job.mtp_last_hidden is None or job.sam is None:
            return None
        draft = job.get_ngram_draft(self.mtp_lookup_max, max(self.lookup_thresh, self.mtp_lookup_min))
        if draft.shape[-1] < self.mtp_lookup_minlen:
            return None
        self._draft_conf_round = None
        self._lookup_round = job.mtp_last_hidden
        self._lookup_len = draft.shape[-1]
        self.lookup_stats[0] += 1
        self.lookup_stats[1] += draft.shape[-1]
        return draft


    def iterate_mtp_lookup_batch(self, draft_tokens):
        """
        Prompt lookup for a batch (EXL3_MTP_LOOKUP_BATCH): rows whose suffix recurs earlier in their context take the
        earlier copy's continuation in place of their MTP draft (or the no-draft round's single token). The MTP layer
        already ran (or the carry round writes position K), so the post-verify K/V update is the drafted path's.
        Returns the round's draft tensor, the given one if no lookup pays for the padding it adds.
        """
        if self.draft_calibrator is not None:
            return draft_tokens
        if draft_tokens is None and self._carry_round is None:
            return draft_tokens
        jobs = [job for job in self.active_jobs if job.is_prefill_done()]
        if len(jobs) < 2:
            return draft_tokens
        replay_cap = self._gdn_replay_cap()
        if (_mtp_batch_off_min and len(jobs) >= _mtp_batch_off_min) or (replay_cap and len(jobs) > replay_cap):
            return draft_tokens
        w = draft_tokens.shape[-1] if draft_tokens is not None else 0
        thresh = max(self.lookup_thresh, self.mtp_lookup_min)
        found = {}
        for row, job in enumerate(jobs):
            if job.sam is None or len(job.sequences) != 1:
                continue
            d = job.get_ngram_draft(self.mtp_lookup_max, thresh)
            if d.shape[-1] >= self.mtp_lookup_minlen and d.shape[-1] > w:
                found[row] = d
        if not found:
            return draft_tokens
        width = max(d.shape[-1] for d in found.values())
        gain = sum(d.shape[-1] - w for d in found.values())
        if 2 * gain < len(jobs) * (width - w):
            return draft_tokens
        out = torch.zeros((len(jobs), width), dtype = torch.long)
        if w:
            out[:, :w].copy_(draft_tokens[:len(jobs)])
            out[:, w:] = out[:, w - 1:w]
        else:
            for row, job in enumerate(jobs):
                out[row, :] = job.sequences[0].sequence_ids.torch()[0, -1]
        for row, d in found.items():
            out[row, :d.shape[-1]].copy_(d[0])
            out[row, d.shape[-1]:] = d[0, -1]
        self._batch_lookup = {row: d.shape[-1] for row, d in found.items()}
        self.lookup_stats[0] += len(found)
        self.lookup_stats[1] += sum(self._batch_lookup.values())
        return out


    # TODO: Refactor, share code with other draft fns
    def iterate_draftmodel_dflash_gen(self, results: list):

        self._draft_conf_round = None

        # Get shape of active batch
        batch_size = 0
        max_seq_len = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            max_seq_len = max(
                max_seq_len,
                job.get_max_seq_len() + self.num_draft_tokens + 1,
                job.get_max_seq_len() + self.draft_model.config.block_size + 1
            )
            batch_size += 1
        if batch_size == 0:
            return None

        # The diffusion drafter always runs at its fixed block size, dynamic window truncates the drafted block
        window = self.num_draft_tokens
        if self.adaptive_window is not None and _adapt_window_enable:
            window = self.adaptive_window.choose()

        # Create block index table for batch
        max_pages_batch = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        # Pinned staging (as iterate_gen), so the uploads are stream-ordered instead of blocking
        # pageable copies; the draft's own buffers, since the target's are still in flight
        max_pages_batch = (max_pages_batch + 15) // 16 * 16
        block_index = self._staging("draft_block_index", batch_size, max_pages_batch)
        block_index.zero_()
        cache_seqlens = self._staging("draft_cache_seqlens", batch_size)
        batch = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            for seq in job.sequences:
                seq_block_index = seq.block_index_tensor[:, :max_pages_batch]
                block_index[batch:batch+1, :seq_block_index.shape[-1]].copy_(seq_block_index)
                cache_seqlens[batch] = seq.kv_position
                batch += 1

        # Collect input IDs
        input_ids_list = []
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            if job.time_first_token is None:
                cuda_sync_active()
                job.time_first_token = time.time()
            job_ids = job.get_input_ids_list()
            input_ids_list += job_ids
        batch_ids = self.draft_input_ids_pinned[:batch_size, :]
        batch_ids.copy_(torch.cat(input_ids_list, dim = 0))

        # Run draft model
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_index,
            "cache": self.draft_cache,
            "cache_seqlens": cache_seqlens,
        }
        if self.draft_calibrator is not None:
            params["export_draft_conf"] = True
        out_state = self.draft_model.forward(
            input_ids = batch_ids,
            params = params,
        )
        new_ids = self.draft_model.sample_from_state(out_state, params)

        # Draft models with a confidence head cap the usable draft length per round;
        # 0 means no draft position cleared the threshold, so skip drafting entirely
        conf_len = params.get("draft_confidence_len")
        if conf_len is not None:
            if conf_len == 0:
                return None
            window = min(window, conf_len)

        # Crop out the first token after sampling to keep batch contiguous for lm_head
        new_ids = new_ids[:, 1:]

        # Confidence-calibrated truncation: cut the batch window at the first position whose
        # drafter confidence falls below the calibrated threshold, taking the longest cut across
        # rows (jobs wanting less just reject earlier). The full block and
        # its scores are kept so iterate_gen can label the verified positions afterwards
        draft_conf = params.get("draft_conf")
        if self.draft_calibrator is not None and draft_conf is not None:
            conf = draft_conf[:batch_size, 1:].float().cpu()
            ids_full = new_ids[:batch_size, :].cpu()
            thr = self.draft_calibrator.threshold()
            below = conf[:, :window] < thr
            any_below = below.any(dim = 1)
            first_below = below.int().argmax(dim = 1)
            cuts = torch.where(any_below, first_below, torch.full_like(first_below, window))
            w_used = int(cuts.max().item())
            self._draft_conf_round = {"ids": ids_full, "conf": conf, "window": w_used}
            if w_used == 0:
                return None
            window = w_used

        # Stream-ordered readback: a blocking copy into pinned memory idles the GPU for ~0.25 ms on ROCm
        self.draft_ids_pinned[:batch_size, :window].copy_(new_ids[:batch_size, :window], non_blocking = _draft_nb_enable)
        if _draft_nb_enable:
            torch.cuda.current_stream(new_ids.device).synchronize()
        return self.draft_ids_pinned[:, :window]


    def iterate_ngram_gen(self, results: list):

        # Get shape of active batch
        batch_size = 0
        max_seq_len = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            max_seq_len = max(max_seq_len, job.get_max_seq_len() + self.num_draft_tokens + 1)
            batch_size += 1
        if batch_size == 0:
            return None

        # Generate draft
        window = self.num_draft_tokens
        draft_ids = []
        min_len = window
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            d = job.get_ngram_draft(window)
            min_len = min(min_len, d.shape[-1])
            draft_ids.append(d)

        if min_len == 0:
            return None

        # Trim to minimum length in batch
        draft_ids = torch.cat([d[:, :min_len] for d in draft_ids], dim = 0)
        return draft_ids


    def _log_cache_wait(self, job):
        """
        A job that has waited over a minute to start: once a minute, what it needs against what the page table has,
        and how many referenced pages the active jobs actually hold (referenced pages beyond those would be stuck)
        """
        now = time.time()
        t0 = getattr(job, "_wait_t0", None)
        if t0 is None:
            job._wait_t0 = now
            return
        if now - t0 < 60 or now - getattr(job, "_wait_logged", 0) < 60:
            return
        job._wait_logged = now
        held = set()
        for j in self.active_jobs:
            for seq in j.sequences:
                for page in seq.allocated_pages:
                    held.add(id(page))
        print(f" -- waiting {now - t0:.0f} s to start: prompt {len(job.sequences[0].input_ids)} tokens needs "
              f"{job.current_new_pages_required()} pages; {self.pagetable.num_unreferenced_pages()} unreferenced, "
              f"{len(self.pagetable.referenced_pages)} referenced (active jobs hold {len(held)}), "
              f"{len(self.active_jobs)} active, {len(self.pending_jobs)} pending, batch {self.max_batch_size}",
              flush = True)

    def _prefill_group_select(self, jobs):
        """
        Jobs whose next prompt chunks are read together this round: single-sequence jobs with a prompt chunk pending
        of at least the CPU worker's streaming row minimum, smallest first, up to max_chunk_size tokens in total (the
        rows one chunk may hold, so the VRAM a prefill round needs stays what the load budgeted). Fewer than two: none.
        """
        cand = []
        for job in jobs:
            if job.is_prefill_done() or len(job.sequences) != 1 or job.embeddings:
                continue
            n = min(job.prefill_remaining(), self.max_chunk_size)
            if n >= 32:
                cand.append((n, job))
        cand.sort(key = lambda c: c[0])
        cap = min(self.max_chunk_size, _pf_group_max_tokens) if _pf_group_max_tokens > 0 else self.max_chunk_size
        group, total = [], 0
        for n, job in cand:
            if total + n > cap:
                break
            group.append(job)
            total += n
        return group if len(group) >= 2 else []

    def _prefill_grouped(self, jobs, results):
        """One prefill round of several jobs, their chunks interleaved per MoE layer (see PrefillGroup)"""
        from .prefill_group import PrefillGroup
        def make(job):
            def run():
                try:
                    job.prefill(results)
                except Exception as e:
                    self.reap_failed_job(job, e, results)
            return run
        self._pf_group = PrefillGroup()
        t0 = time.perf_counter()
        try:
            self._pf_group.run([make(job) for job in jobs])
        finally:
            self._pf_group = None
        if _pf_group_log:
            cuda_sync_active()
            print(f" -- prefill group: {len(jobs)} jobs, "
                  f"{time.perf_counter() - t0:.2f} s", flush = True)

    def _resolve_special_token_id(self, env_key: str | None, piece: str) -> int | None:
        if env_key:
            raw = os.environ.get(env_key, "").strip()
            if raw:
                try:
                    return int(raw)
                except ValueError:
                    pass
        tok = self.tokenizer
        if tok is None:
            return None
        hf_tok = getattr(tok, "tokenizer", None)
        if hf_tok is not None and hasattr(hf_tok, "token_to_id"):
            tid = hf_tok.token_to_id(piece)
            if tid is not None:
                return int(tid)
        if hasattr(tok, "encode"):
            try:
                ids = tok.encode(piece, encode_special_tokens = True)
                if isinstance(ids, torch.Tensor) and ids.numel() == 1:
                    return int(ids.item())
            except Exception:
                pass
        return None

    def _init_sequence_loop_state(self, seq, rq_loop_seq_state: tuple | None = None) -> None:
        adapter = self._loop_adapter
        if adapter is None:
            return
        if rq_loop_seq_state is not None:
            (
                seq.loop_passes,
                seq.loop_root_hash,
                seq.loop_t1_uncached,
                seq.in_thinking,
                seq.think_closed,
            ) = rq_loop_seq_state
            return

        cfg = adapter.cfg
        seq.loop_passes = cfg.num_passes
        seq.loop_root_hash = None
        seq.loop_t1_uncached = False
        seq.in_thinking = False
        seq.think_closed = False

        ts_id = self._think_start_token_id
        te_id = self._think_end_token_id
        if ts_id is None and te_id is None:
            return

        ids = seq.sequence_ids.torch()[0]
        turn_start = max(0, ids.shape[0] - 32)
        if self._im_start_token_id is not None and ids.shape[0] > 0:
            im_pos = torch.nonzero(ids == self._im_start_token_id, as_tuple = False)
            if im_pos.numel() > 0:
                turn_start = int(im_pos[-1].item())
        tail = ids[turn_start:].tolist()

        pos_s = -1
        pos_e = -1
        for idx_t, tid in enumerate(tail):
            if ts_id is not None and tid == ts_id:
                pos_s = idx_t
            elif te_id is not None and tid == te_id:
                pos_e = idx_t

        if pos_s >= 0 and (pos_e < 0 or pos_s > pos_e):
            seq.in_thinking = True
            seq.think_closed = False
            seq.loop_passes = cfg.num_passes
        elif pos_e >= 0 and pos_s >= 0 and pos_e > pos_s:
            seq.in_thinking = False
            seq.think_closed = True
            if cfg.adaptive_think:
                seq.loop_passes = 1
                seq.loop_root_hash = _T1_ROOT_HASH

    def _on_seq_token(self, seq, token_id: int) -> None:
        adapter = self._loop_adapter
        if adapter is None:
            return
        ts_id = self._think_start_token_id
        te_id = self._think_end_token_id
        if ts_id is not None and token_id == ts_id:
            seq.in_thinking = True
        elif te_id is not None and token_id == te_id:
            seq.in_thinking = False
            seq.think_closed = True
            if adapter.cfg.adaptive_post_think and seq.loop_passes != 1:
                seq.loop_passes = 1
                seq.loop_t1_uncached = True

    def _forward_adaptive_loop(self, batch_ids, params, batch_jobs):
        adapter = self._loop_adapter
        cfg = adapter.cfg
        row_passes: list[int] = []
        row_think: list[bool] = []
        for job in batch_jobs:
            for seq in job.sequences:
                row_passes.append(seq.loop_passes or cfg.num_passes)
                row_think.append(bool(seq.in_thinking))

        if len(set(row_passes)) == 1:
            p_val = row_passes[0]
            params["loop_passes"] = p_val
            if cfg.loop_cd_think_only and p_val > 1:
                if not any(row_think):
                    params["loop_cd_active"] = False
                elif all(row_think):
                    params["loop_cd_active"] = True
                else:
                    params["loop_cd_active"] = True
                    params["loop_cd_row_scale"] = torch.tensor(
                        [1.0 if t else 0.0 for t in row_think],
                        dtype = torch.float32,
                        device = adapter.device,
                    )
            if (
                _mb_overlap != "0" and batch_ids.shape[0] >= _mb_overlap_min and
                len(batch_jobs) == batch_ids.shape[0] and
                not params.get("indexed_embeddings") and not self.model.loaded_tp
            ):
                return self._forward_micro_batches(batch_ids, params)
            return self.model.forward(input_ids = batch_ids, params = params)

        bsz = batch_ids.shape[0]
        batch_states = params.get("recurrent_states")
        if batch_states is not None and len(batch_states) != bsz:
            return self.model.forward(input_ids = batch_ids, params = params)

        if (
            _loop_fused_mixed and
            not self.model.loaded_tp and
            not cfg.t1_skip_coda and
            set(row_passes) == {1, cfg.num_passes}
        ):
            params["loop_passes"] = cfg.num_passes
            params["loop_row_passes"] = tuple(row_passes)
            if cfg.loop_cd_think_only:
                params["loop_row_think"] = tuple(row_think)
            return self.model.forward(input_ids = batch_ids, params = params)

        groups: dict[int, list[int]] = {}
        for idx_r, pv in enumerate(row_passes):
            groups.setdefault(pv, []).append(idx_r)

        out_logits = None
        out_states = None
        for pv in sorted(groups.keys()):
            sub_idx = groups[pv]
            idx_dev = torch.tensor(sub_idx, dtype = torch.long)
            p = dict(params)
            p.pop("pinned_staging", None)
            p.pop("export_states", None)
            p["loop_passes"] = pv
            p["block_table"] = params["block_table"][idx_dev]
            p["cache_seqlens"] = params["cache_seqlens"][idx_dev]
            if params.get("positions") is not None:
                p["positions"] = params["positions"][idx_dev]
            if batch_states is not None:
                p["recurrent_states"] = [batch_states[i] for i in sub_idx]
            if cfg.loop_cd_think_only and pv > 1:
                sub_think = [row_think[i] for i in sub_idx]
                if not any(sub_think):
                    p["loop_cd_active"] = False
                elif all(sub_think):
                    p["loop_cd_active"] = True
                else:
                    p["loop_cd_active"] = True
                    p["loop_cd_row_scale"] = torch.tensor(
                        [1.0 if t else 0.0 for t in sub_think],
                        dtype = torch.float32,
                        device = adapter.device,
                    )
            sub_logits = self.model.forward(
                input_ids = batch_ids[idx_dev],
                params = p,
            )
            if out_logits is None:
                out_logits = torch.empty(
                    (bsz, sub_logits.shape[1], sub_logits.shape[2]),
                    dtype = sub_logits.dtype,
                    device = sub_logits.device,
                )
            idx_out = idx_dev.to(device = sub_logits.device)
            out_logits[idx_out] = sub_logits

            sub_exp = p.get("export_states")
            if sub_exp is not None:
                if out_states is None:
                    out_states = [
                        torch.empty(
                            (bsz, st.shape[1], st.shape[2]),
                            dtype = st.dtype,
                            device = st.device,
                        )
                        for st in sub_exp
                    ]
                for s_i, st in enumerate(sub_exp):
                    out_states[s_i][idx_out.to(device = st.device)] = st

        if out_states is not None:
            params["export_states"] = out_states
        return out_logits

    def _forward_micro_batches(self, batch_ids, params):
        """
        Decode forward of one-sequence jobs as two micro-batches (rows split in half) through
        Model.forward_overlap. Row-indexed inputs are sliced per micro-batch; outputs (logits, the exported trunk
        states for the draft model) are concatenated back in row order, so the caller sees one batch.
        """
        bsz = batch_ids.shape[0]
        cut = bsz // 2
        batches = []
        for r0, r1 in ((0, cut), (cut, bsz)):
            p = dict(params)
            # The embedding's pinned upload buffer is keyed by shape: two micro-batches of one shape would rewrite
            # it before the first upload ran
            p.pop("pinned_staging", None)
            p["block_table"] = params["block_table"][r0:r1]
            p["cache_seqlens"] = params["cache_seqlens"][r0:r1]
            if params.get("positions") is not None:
                p["positions"] = params["positions"][r0:r1]
            if params.get("recurrent_states") is not None:
                p["recurrent_states"] = params["recurrent_states"][r0:r1]
            if params.get("loop_cd_row_scale") is not None:
                p["loop_cd_row_scale"] = params["loop_cd_row_scale"][r0:r1]
            batches.append((batch_ids[r0:r1], p))
        outs = self.model.forward_overlap(batches, interleave = _mb_overlap != "seq")
        states = [p.get("export_states") for _, p in batches]
        if states[0] is not None:
            params["export_states"] = [torch.cat(parts, dim = 0) for parts in zip(*states)]
        return torch.cat(outs, dim = 0)

    def _staging(self, name, rows: int, width: int | None = None, dtype = torch.int32):
        """
        Reusable pinned staging buffer, keyed by name and row width, grown by rows on demand.
        """
        key = (name, width)
        buf = self.staging_buffers.get(key)
        if buf is None or buf.shape[0] < rows:
            alloc_rows = max(rows, 32)
            shape = (alloc_rows,) if width is None else (alloc_rows, width)
            buf = torch.zeros(shape, dtype = dtype, pin_memory = True)
            self.staging_buffers[key] = buf
        return buf[:rows]


    def iterate_gen(self, results: list, draft_tokens: torch.Tensor | None = None):

        # Get shape of active batch
        # Only jobs that have finished prefill can participate in token generation. The maximum sequence length
        # determines how many cache pages the temporary block table needs for this iteration.
        batch_size = 0
        max_seq_len = 0
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            max_seq_len = max(max_seq_len, job.get_max_seq_len() + self.num_draft_tokens)
            batch_size += len(job.sequences)
        if batch_size == 0:
            return
        if draft_tokens is not None:
            max_seq_len += draft_tokens.shape[-1]

        # Create block index table for batch
        # The model sees a compact batch, so build per-row mappings from logical page positions to physical cache
        # page indices, along with current cache lengths and optional MRoPE position offsets.
        # Block-table width is padded to a multiple of 16 pages so the pinned staging buffers
        # cover a few distinct widths only; the extra (zeroed) columns are never dereferenced
        # since the kernels bound their reads by the cache lengths
        max_pages_batch = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        max_pages_batch = (max_pages_batch + 15) // 16 * 16
        block_index = self._staging("block_index", batch_size, max_pages_batch)
        block_index.zero_()
        cache_seqlens = self._staging("cache_seqlens", batch_size)
        batch = 0
        use_offsets = "mrope" in self.model.caps
        positions = self._staging("positions", batch_size) if use_offsets else None
        for job in self.active_jobs:
            if not job.is_prefill_done(): continue
            for seq in job.sequences:
                seq_block_index = seq.block_index_tensor[:, :max_pages_batch]
                block_index[batch:batch+1, :seq_block_index.shape[-1]].copy_(seq_block_index)
                cache_seqlens[batch] = seq.kv_position
                if use_offsets:
                    positions[batch] = seq.kv_position + job.alt_rope_offset
                batch += 1

        # Collect input IDs and indexed embeddings
        # Jobs may contribute multiple sequence rows. logit_mapping records the slice of the model output that
        # belongs to each active job, while batch_jobs keeps the corresponding Job objects in compact-batch order.
        input_ids_list = []
        active_embeddings = []
        logit_mapping = []
        batch_jobs = []
        for job in self.active_jobs:
            logit_mapping.append(len(input_ids_list))
            if not job.is_prefill_done(): continue
            if job.time_first_token is None:
                cuda_sync_active()
                job.time_first_token = time.time()
            job_ids = job.get_input_ids_list(draft_tokens, len(input_ids_list), add_to_cache = True)
            input_ids_list += job_ids
            batch_jobs.append(job)
            active_embeddings += job.embeddings
        logit_mapping.append(len(input_ids_list))
        ids_width = input_ids_list[0].shape[-1]
        if all(ids.shape[-1] == ids_width for ids in input_ids_list):
            ids_staging = self._staging("batch_ids", len(input_ids_list), ids_width, torch.long)
            batch_ids = torch.cat(input_ids_list, dim = 0, out = ids_staging)
        else:
            batch_ids = torch.cat(input_ids_list, dim = 0)

        # Collect recurrent states for batch
        # Recurrent models carry mutable state beside the K/V cache; pass one state object per compact batch job so
        # the model can advance or rewind it consistently with accepted draft tokens.
        batch_states = None
        if self.recurrent_cache is not None:
            batch_states = [job.recurrent_state for job in batch_jobs]
            if draft_tokens is not None:
                for r_idx, st in enumerate(batch_states):
                    if st is not None:
                        st.replay_slot = r_idx

        # GPU workload is scheduled here, so launch any sampling filters that can run in the background
        for job in batch_jobs:
            if job.new_tokens < 0: continue
            assert len(job.filter_futures) == 0
            for f in job.filters:
                if not f.is_active: continue
                if f.use_background_worker():
                    job.filter_futures.append(self.filter_pool.submit(f.get_next_logit_mask))
                else:
                    job.filter_futures.append(None)

        # Get logit batch from model. Forward writes new K/V entries into the cache for the supplied positions and
        # returns logits for either one target token or a target-plus-draft verification window.
        params = {
            "attn_mode": "flash_attn",
            "block_table": block_index,
            "cache": self.cache,
            "cache_seqlens": cache_seqlens,
            "recurrent_states": batch_states,
            "indexed_embeddings": active_embeddings,
            "positions": positions,
            "recurrent_history": draft_tokens is not None,
            "pinned_staging": True,
        }
        if self.draft_model:
            params.update(self.draft_model.draft_verifier_params)
        if (
            self._loop_adapter is not None and (
                self._loop_adapter.cfg.adaptive_think or
                self._loop_adapter.cfg.adaptive_post_think or
                self._loop_adapter.cfg.loop_cd_think_only
            )
        ):
            batch_logits = self._forward_adaptive_loop(batch_ids, params, batch_jobs)
        elif (
            _mb_overlap != "0" and batch_size >= _mb_overlap_min and len(batch_jobs) == batch_size and
            not active_embeddings and not self.model.loaded_tp
        ):
            batch_logits = self._forward_micro_batches(batch_ids, params)
        else:
            batch_logits = self.model.forward(
                input_ids = batch_ids,
                params = params,
            )

        # Keep only the fields needed below for draft-cache updates and drop the params dict so it cannot extend
        # references to recurrent state objects past this iteration.
        p_export_states = params.get("export_states")
        p_cache_seqlens = params.get("cache_seqlens")
        params = None

        # Background filters were launched before forward(); synchronous filters run now to overlap CPU work with
        # queued GPU execution as much as possible.
        for job in batch_jobs:
            if job.new_tokens < 0: continue
            assert len(job.logit_masks) == 0
            for f in job.filters:
                if not f.is_active: continue
                if f.use_background_worker():
                    job.logit_masks.append(None)
                else:
                    job.logit_masks.append(f.get_next_logit_mask())

        # Prepare past IDs (for sequences that need them for repetition penalty etc.) and logit masks where needed
        for job in batch_jobs:
            job.prepare_logit_mask()
            job.prepare_sampling_past_ids()

        # TODO: Batch sampling
        # Pass to jobs to sample
        # Sampling is still job-by-job. Each accepted token updates job state, may emit a stream result, may finish
        # the job, or may request requeueing once the configured per-job token budget is reached.
        completed_jobs = []
        requeuing_jobs = []
        accepted_lengths = []
        rewound_jobs = set()
        j = 0

        # Reject the trailing draft positions after the last accepted token at index i: count them, roll back the
        # job's recurrent state and return cache pages to the accepted position
        def reject_remainder(job_, j_, i_, batch_states_):
            num_rejected = batch_logits.shape[1] - 1 - i_
            if num_rejected == 0:
                return 0
            job_.rejected_draft_tokens += num_rejected

            # Rewind recurrent states
            if batch_states_ is not None:
                batch_states_[j_].rewind(num_rejected)

            # Rewind cache position (draft model cache layout is always the same as target)
            for seq_ in job_.sequences:
                r = num_rejected
                while r:
                    pos = seq_.kv_position + r
                    page = seq_.allocated_pages[(pos - 1) // PAGE_SIZE]
                    rp = min(page.kv_position, r)
                    page.kv_position -= rp
                    r -= rp
            return num_rejected

        # Without a draft, each job samples exactly one independent token, so all sampler chains
        # are launched first and the results collected in a second pass: the first collect
        # absorbs the whole GPU tail and the remaining reads are cheap, instead of one full
        # launch-to-readback round trip per job. Sampler launch order (and with it each job's
        # RNG draw) matches the serial loop exactly. Per-job constraints (filters, penalties)
        # are unaffected because no job's token depends on another job's result.
        if draft_tokens is None and batch_logits.shape[1] == 1:
            # Single-token results stage through one pinned buffer and one synchronize, so the
            # batch pays one launch-to-readback round trip instead of one per job
            pinned = self.sample_pinned
            if pinned is None or pinned.shape[0] < batch_size:
                self.sample_pinned = pinned = torch.empty(
                    (max(batch_size, 32), 1), dtype = torch.long, pin_memory = True
                )
            launched = []
            for job, a, b in zip(self.active_jobs, logit_mapping[:-1], logit_mapping[1:]):
                if a == b: continue
                token_logits = batch_logits[a:b, :, :]
                sampled = job.receive_logits(token_logits)
                next_token = sampled[0]
                if next_token.is_cuda and next_token.numel() == 1:
                    k = len(launched)
                    pinned[k:k + 1].copy_(next_token.view(1, 1), non_blocking = True)
                    sampled = (pinned[k:k + 1],) + sampled[1:]
                launched.append((job, token_logits, sampled))
            if launched:
                torch.cuda.synchronize(batch_logits.device)

            for job, token_logits, (next_token, next_k_tokens, next_k_probs, next_prob) in launched:
                eos, sampled_token, rq = job.receive_sample(
                    token_logits,
                    next_token,
                    next_k_tokens,
                    next_k_probs,
                    next_prob,
                    results,
                )
                # Single-token rewinds need no batch cleanup, but the post-batch draft carry update must still be
                # suppressed so it doesn't resurrect a stale MTP state
                if job.checkpoint_rewound:
                    job.checkpoint_rewound = False
                    rewound_jobs.add(id(job))

                # Requeue. Requeueing is only supported for single-sequence jobs because the replacement job
                # uses the full sequence generated so far as its next prompt.
                if len(job.sequences) == 1 and rq:
                    requeuing_jobs.append(job)
                elif eos:
                    completed_jobs.append(job)
                accepted_lengths.append(1)

        # With a draft, positions within a job are consumed strictly serially: acceptance of
        # position n gates position n+1, and constrained-decoding masks and sampling past IDs
        # must advance between positions.
        else:
            # Jobs whose sampling state can't change inside the window sample every verified position in one
            # batched launch, and all of them come back with a single synchronize, instead of one sampler
            # launch plus a blocking readback per position
            presampled = {}
            if draft_tokens is not None and _presample_enable:
                launched = []
                for idx, (job, a, b) in enumerate(zip(self.active_jobs, logit_mapping[:-1], logit_mapping[1:])):
                    if a == b or b - a != 1 or not job.can_presample_window(): continue
                    launched.append((idx, job.presample_window(batch_logits[a:b, :, :])))
                if launched:
                    width = batch_logits.shape[1]
                    staging = self._staging("presample", len(launched), width, torch.long)
                    for k, (idx, s_) in enumerate(launched):
                        staging[k:k + 1].copy_(s_.view(1, width), non_blocking = True)
                    torch.cuda.synchronize(batch_logits.device)
                    for k, (idx, _) in enumerate(launched):
                        presampled[idx] = staging[k:k + 1].clone()

            for idx, (job, a, b) in enumerate(zip(self.active_jobs, logit_mapping[:-1], logit_mapping[1:])):
                if a == b: continue
                job_logits = batch_logits[a:b, :, :]
                accepted_length = 1
                rejected = 0
                pre = presampled.get(idx)

                for i in range(batch_logits.shape[1]):
                    token_logits = job_logits[:, i:i + 1, :]
                    # A banned-string checkpoint opened inside the window can block tokens at later
                    # positions: sample those one at a time again
                    if pre is not None and job.checkpoint is not None:
                        pre = None
                    if pre is not None:
                        next_token, next_k_tokens, next_k_probs, next_prob = pre[:, i:i + 1], None, None, None
                    else:
                        next_token, next_k_tokens, next_k_probs, next_prob = job.receive_logits(
                            token_logits,
                        )
                    eos, sampled_token, rq = job.receive_sample(
                        token_logits,
                        next_token,
                        next_k_tokens,
                        next_k_probs,
                        next_prob,
                        results,
                    )

                    # Requeue. Requeueing is only supported for single-sequence jobs because the replacement job
                    # uses the full sequence generated so far as its next prompt. Unconsumed draft positions must
                    # be rejected here so the recurrent state and page positions match the accepted sequence
                    # before the requeue stash.
                    if len(job.sequences) == 1 and rq:
                        if draft_tokens is not None:
                            rejected = reject_remainder(job, j, i, batch_states)
                        requeuing_jobs.append(job)
                        break

                    # EOS. Stop sampling this job immediately once a stop condition, filter condition or max
                    # token limit produces an EOS event. Draft positions from the EOS position onward were fed
                    # to verification but never resolved; count them as rejected so accepted + rejected equals
                    # the number of drafted positions (no cache/state rollback needed, the pages are released).
                    # The EOS stream event was already built inside receive_sample, so patch its counter too
                    if eos:
                        num_unresolved = batch_logits.shape[1] - 1 - i if draft_tokens is not None else 0
                        if num_unresolved:
                            job.rejected_draft_tokens += num_unresolved
                            for r_ in reversed(results):
                                if r_.get("eos") and r_["job"] is job:
                                    if "rejected_draft_tokens" in r_:
                                        r_["rejected_draft_tokens"] = job.rejected_draft_tokens
                                    break
                        completed_jobs.append(job)
                        break

                    # A banned-string match inside receive_sample just rewound the job, resetting cache pages and
                    # rolling back or replacing any recurrent state. The remaining logit positions extend a
                    # sequence that no longer exists, so abandon them; everything is already consistent, and the
                    # usual rejection rollback and state normalization must not run on top of the rewind.
                    if job.checkpoint_rewound:
                        job.checkpoint_rewound = False
                        rewound_jobs.add(id(job))
                        if draft_tokens is not None:
                            job.rejected_draft_tokens += batch_logits.shape[1] - 1 - i
                            rejected = -1
                        break

                    # Continue sampling from logit batch as long as result matches draft, unless hitting
                    # checkpoint mark. For speculative decoding, consume additional logits only while the
                    # sampled target token matches the draft token. A recurrent checkpoint boundary also stops
                    # draft acceptance so state can be stashed at an exact page boundary.
                    if draft_tokens is not None and i < batch_logits.shape[1] - 1:
                        cp_boundary = batch_states is not None and job.is_checkpoint_boundary()
                        if draft_tokens[j, i].item() != sampled_token.item() or cp_boundary:
                            rejected = reject_remainder(job, j, i, batch_states)
                            break

                        # Accept draft token
                        else:
                            job.accepted_draft_tokens += 1
                            accepted_length += 1

                            # Advance filters
                            for f in job.filters:
                                if not f.is_active: continue
                                if f.use_background_worker():
                                    job.filter_futures.append(self.filter_pool.submit(f.get_next_logit_mask))
                                else:
                                    job.logit_masks.append(f.get_next_logit_mask())
                                    job.filter_futures.append(None)

                            # Update masks and past IDs
                            job.prepare_logit_mask()
                            job.prepare_sampling_past_ids()

                # Make sure outgoing state is valid if entire draft was accepted
                if batch_states and draft_tokens is not None and rejected == 0:
                    batch_states[j].rewind(0)

                # Record per-round draft stats. Skip abandoned windows (banned-string rewind);
                # checkpoint-boundary truncations are rare enough to count as ordinary rejections.
                if draft_tokens is not None and rejected != -1:
                    if self.adaptive_window is not None:
                        self.adaptive_window.update(draft_tokens.shape[-1], accepted_length - 1)
                    if self.record_draft_stats:
                        job.draft_stats.append((
                            job.new_tokens,
                            draft_tokens.shape[-1],
                            accepted_length - 1,
                        ))

                accepted_lengths.append(accepted_length)
                j += 1

        # Update the draft-confidence calibration with this round's verification outcomes (any
        # draft-model mode)
        if self.draft_calibrator is not None and self._draft_conf_round is not None:
            st = self._draft_conf_round
            self._draft_conf_round = None
            cal = self.draft_calibrator
            row = 0
            for job, a_idx, b_idx in zip(self.active_jobs, logit_mapping[:-1], logit_mapping[1:]):
                if a_idx == b_idx: continue
                accepted_length = accepted_lengths[row]
                conf = st["conf"][row]
                ids_full = st["ids"][row]
                row += 1
                if id(job) in rewound_jobs:
                    continue
                a = accepted_length - 1
                for i in range(a):
                    cal.add_label(conf[i].item(), True)
                if a < conf.shape[-1]:
                    seq = job.sequences[0]
                    n = len(seq.sequence_ids)
                    tail = seq.sequence_ids.torch_slice(n - 1, n).item()
                    cal.add_label(conf[a].item(), ids_full[a].item() == tail)
            cal.decay_step()

        # Accept new target_hidden if DFlash. DFlash draft models can update their cache from target-model hidden
        # states for the tokens accepted above, keeping draft and target cache layouts aligned.
        if self.dflash_draft:
            self.draft_model.update_kv_from_target(
                target_hidden = p_export_states,
                cache = self.draft_cache,
                lengths = accepted_lengths,
                params = {
                    "block_table": block_index,
                    "cache_seqlens": p_cache_seqlens,
                }
            )

        # Accept new target_hidden if MTP. MTP draft models can update their cache from target-model hidden
        # states for the tokens accepted above, keeping draft and target cache layouts aligned.
        if self.mtp_draft:
            target_hidden = p_export_states[-1]
            accepted_idx = 0
            # A round without drafts (EXL3_MTP_BATCH_DRAFTS=0): the MTP layer never ran, so write its K/V for the one
            # accepted position of every row, paired with the row's carry state, in one pass
            carry = self._carry_round
            if carry is not None and not rewound_jobs:
                self.draft_model.prefill(
                    batch_ids[:, :1],
                    {
                        "attn_mode": "flash_attn",
                        "block_table": block_index,
                        "cache": self.draft_cache,
                        "cache_seqlens": p_cache_seqlens,
                        "target_hidden": carry,
                    },
                )
                carry = None
            for job, a_idx, b_idx in zip(self.active_jobs, logit_mapping[:-1], logit_mapping[1:]):
                if a_idx == b_idx:
                    continue
                accepted_length = accepted_lengths[accepted_idx]
                accepted_idx += 1

                # A banned-string rewind invalidated this job's carry; leave it unset so drafting pauses until the
                # next target forward provides a fresh one, and don't propagate hidden states from the abandoned
                # window into the draft cache
                if id(job) in rewound_jobs:
                    continue

                # A batched lookup row tunes the shared match threshold as the single-job lookup does
                if self._batch_lookup is not None and a_idx in self._batch_lookup:
                    n_look = self._batch_lookup[a_idx]
                    self.lookup_stats[2] += accepted_length - 1
                    if accepted_length - 1 >= n_look:
                        self.lookup_thresh = max(self.mtp_lookup_min, self.lookup_thresh - 1)
                    elif 2 * (accepted_length - 1) < n_look:
                        self.lookup_thresh = min(64, self.lookup_thresh + 2)

                # A prompt-lookup round never ran the MTP layer: write its K/V for every accepted position
                # K..K+A-1, the first paired with the carry state the MTP would have drafted from
                if self._lookup_round is not None:
                    self.lookup_stats[2] += accepted_length - 1
                    if accepted_length - 1 >= self._lookup_len:
                        self.lookup_thresh = max(self.mtp_lookup_min, self.lookup_thresh - 1)
                    elif 2 * (accepted_length - 1) < self._lookup_len:
                        self.lookup_thresh = min(64, self.lookup_thresh + 2)
                    self.draft_model.prefill(
                        batch_ids[a_idx:b_idx, :accepted_length],
                        {
                            "attn_mode": "flash_attn",
                            "block_table": block_index[a_idx:b_idx],
                            "cache": self.draft_cache,
                            "cache_seqlens": p_cache_seqlens[a_idx:b_idx],
                            "target_hidden": torch.cat(
                                (self._lookup_round, target_hidden[a_idx:b_idx, :accepted_length - 1, :]),
                                dim = 1,
                            ),
                        },
                    )

                # A round without drafts beside a rewound job: the carry K/V write row by row
                elif carry is not None:
                    self.draft_model.prefill(
                        batch_ids[a_idx:b_idx, :1],
                        {
                            "attn_mode": "flash_attn",
                            "block_table": block_index[a_idx:b_idx],
                            "cache": self.draft_cache,
                            "cache_seqlens": p_cache_seqlens[a_idx:b_idx],
                            "target_hidden": carry[a_idx:b_idx],
                        },
                    )

                # Position K was drafted from the last target state already. Replace accepted
                # speculative positions K+1..K+A-1 with the corresponding target-state inputs.
                elif accepted_length > 1:
                    self.draft_model.prefill(
                        batch_ids[a_idx:b_idx, 1:accepted_length],
                        {
                            "attn_mode": "flash_attn",
                            "block_table": block_index[a_idx:b_idx],
                            "cache": self.draft_cache,
                            "cache_seqlens": p_cache_seqlens[a_idx:b_idx] + 1,
                            "target_hidden": target_hidden[a_idx:b_idx, :accepted_length - 1, :],
                        },
                    )

                # The next unprocessed token is paired with the preceding target hidden state.
                job.mtp_last_hidden = target_hidden[
                    a_idx:b_idx, accepted_length - 1:accepted_length, :
                ].clone()

        # Release pages for completed jobs. Finished and requeued jobs no longer need their active page references.
        # Requeued recurrent jobs may stash the last checkpoint first so the next queued job can resume from cached
        # recurrent state.
        num_jobs = self.num_remaining_jobs()
        for job in completed_jobs + requeuing_jobs:
            if job in requeuing_jobs and self.recurrent_cache is not None:
                job.maybe_stash_recurrent(self.recurrent_cache, PAGE_SIZE)
            job.deallocate_pages()
            self.active_jobs.remove(job)

        # Requeue jobs. Puts replacement jobs at the front so long generations continue promptly after they yield
        # their cache pages.
        for job in requeuing_jobs:
            rq_job = job.prepare_for_requeue()
            self.pending_jobs.insert(0, rq_job)

        # Defrag. Physical page indices can only be compacted when no active block tables are using them.
        if num_jobs and not self.num_remaining_jobs():
            self.on_queue_drained()


    def reap_failed_job(self, job, error, results: list):
        """
        Contain a per-job failure so the generator stays usable for other jobs: release the
        failed job's pages and recurrent state, drop it from the active set, and append an
        error result carrying the standard serial/stage/eos fields. The async wrapper
        delivers the raw exception to that job's consumer only (AsyncJob.__aiter__ re-raises
        queued exceptions) and the sync generate() API raises it, instead of the failure
        escaping to _run_iteration, which latches AsyncGenerator.error permanently and kills
        the iteration task for every job.
        """
        try:
            job.deallocate_pages()
        except Exception:
            logger.error(
                "reap_failed_job: deallocate_pages() raised while cleaning up failed "
                "job %s; pages or recurrent state may be stranded",
                job,
                exc_info = True,
            )
        if job in self.active_jobs:
            self.active_jobs.remove(job)
        results.append({
            "job": job,
            "serial": job.serial_number,
            "stage": "error",
            "eos": True,
            "error": error,
        })


    def iterate_start_jobs(self, results: list):
        """
        Move pending jobs into the active set when batch and cache capacity allow.

        Jobs are considered in queue order, but a job can be skipped temporarily if it would exceed max_batch_size
        or needs more fresh pages than are currently unreferenced. Later jobs may start if they fit, which improves
        utilization, but each skipped job accumulates a skip count; once any skipped job reaches max_skips, startup
        stops for this iteration to preserve approximate queue fairness. Started jobs allocate their cache pages
        immediately and emit a "started" event.
        """

        # Get current max batch
        current_max_batch = 0
        for job in self.active_jobs:
            current_max_batch += len(job.sequences)

        # Start new jobs if possible
        if (self.pagetable.num_unreferenced_pages() and
            len(self.pending_jobs) and
            current_max_batch < self.max_batch_size):

            skipped_jobs = []
            for job in self.pending_jobs.copy():

                if (len(job.sequences) + current_max_batch > self.max_batch_size or
                        job.current_new_pages_required() > self.pagetable.num_unreferenced_pages()):
                    skipped_jobs.append(job)
                    self._log_cache_wait(job)
                    continue

                # Make sure the job we're about to add doesn't skip a job that's been skipped too many times
                for j in skipped_jobs:
                    if j.skips >= j.max_skips:
                        return
                for j in skipped_jobs:
                    j.skips += 1

                # Add job to active list
                self.pending_jobs.remove(job)
                self.active_jobs.append(job)
                job.activate()

                # Allocate pages for job
                try:
                    job.allocate_pages()
                except Exception as e:
                    self.reap_failed_job(job, e, results)
                    continue
                current_max_batch += len(job.sequences)

                r = {
                    "job": job,
                    "stage": "started",
                    "eos": False,
                    "serial": job.serial_number,
                }
                if job.identifier is not None:
                    r.update({ "identifier": job.identifier })
                results.append(r)


    def generate(
        self,
        prompt: list[tuple] | list[str] | tuple | str,
        max_new_tokens: int | None = None,
        min_new_tokens: int = 0,
        seed: int | None = None,
        sampler: Sampler | list[Sampler] | None = None,
        token_healing: bool = False,
        encode_special_tokens: bool = False,
        decode_special_tokens: bool = False,
        stop_conditions: list[int | str] | None = None,
        add_bos: bool = False,
        abort_event: threading.Event | None = None,
        completion_only: bool = False,
        filters: list[list[Filter]] | list[Filter] | None = None,
        return_last_results: bool = False,
        embeddings: list[MMEmbedding] | list[list[MMEmbedding]] | None = None,
        max_rq_tokens: int | None = None,
        stop_on_loop: tuple[int, int] = None,
        **kwargs
    ):
        """
        This is a utility function for easily generating one or more completions from one or more prompt strings. For
        more versatility and streaming functionality, use the async wrapper or create Job objects directly, enqueue()
        them and call iterate() to receive one token at a time

        :param prompt:
            If this argument is a list, its length determines the batch size, and the output will be a list of strings
            as well. Each prompt is either a string or a pair of prompts for CFG sampling. If CFG is used, sampler
            settings must contain cfg_scale.

        :param sampler:
            Sampler stack settings for all prompts in batch or list of samplers for each prompt.

        :param max_new_tokens:
            Max number of tokens to generate.

        :param min_new_tokens:
            Minimum number of tokens to generate before stop tokens become active. Until this number have been
            sampled, stop tokens are suppressed but stop strings will still end response.

        :param seed:
            Seed for the sampling RNG. Doesn't guarantee perfect determinism from the implementation.

        :param token_healing:
            Apply token healing by regenerating the last token of the input sequence with prefix
            constraint.

        :param encode_special_tokens:
            Encode special tokens (BOS etc.) represented as text in the input. If False, special tokens are
            interpreted as text by the tokenizer.

        :param decode_special_tokens:
            Decode special tokens output by the model. If False, tokens marked as special in the tokenizer
            are decoded as empty strings.

        :param stop_conditions:
            List of strings and/or token IDs that will end generation. The stop condition is not included
            in the output.

        :param add_bos:
            Prepend the tokenizer's specified BOS token to the input.

        :param abort_event:
            Forwarded to the model during generation. Will abort prefill/context ingestion if triggered.

        :param completion_only:
            Only return completion. If False, returned string will include the input prompt.

        :param filters:
            (List of) list of Filters to apply during generation. Each prompt in a batch needs
            its own filter list, or a value of None to disable filters for individual prompts.

        :param return_last_results:
            If True, returns the last results dict for each job

        :param embeddings:
            Optional list of MMEmbeddings to use for, or list of lists for batched generation

        :param max_rq_tokens:
            Maximum number of tokens before job is requeued. Rounded to nearest page boundary. This limits how
            many new pages are allocated in the cache for the job in any one round and allows a single job to use
            the full cache size without limiting concurrency for other jobs.

        :param stop_on_loop:
            Tuple of (window_size: int, min_reps: int), or None. If enabled, generation will end if the last
            window_size tokens sampled make up >= min_reps consecutive instances of a looping string.

        :return:
            Completion(s): (str or list[str] depending on the type of the input prompt argument)
            Optionally, last results: (dict or list[dict] depending on the type of the input prompt argument)
        """

        order = {}
        if isinstance(prompt, list):
            prompts = prompt
        else:
            prompts = [prompt]
            filters = [filters]
            embeddings = [embeddings]

        if not filters:
            filters = [None] * len(prompts)
        else:
            assert len(filters) == len(prompts) and \
                all((f is None or isinstance(f, list)) for f in filters), \
                "If using filters, must provide one filter list (or None-value) per prompt."

        if not embeddings:
            embeddings = [None] * len(prompts)
        else:
            assert len(embeddings) == len(prompts) and all((isinstance(f, list) or not f) for f in embeddings), \
                "Must provide one list of embeddings per prompt."

        prompts = prompt if isinstance(prompt, list) else [prompt]
        batch_size = len(prompts)
        for idx, p in enumerate(prompts):
            if isinstance(p, str):
                input_ids = self.tokenizer.encode(
                    p,
                    encode_special_tokens = encode_special_tokens,
                    add_bos = add_bos,
                    embeddings = embeddings[idx]
                )
            elif isinstance(p, tuple):
                input_ids = [self.tokenizer.encode(
                    p_,
                    encode_special_tokens = encode_special_tokens,
                    add_bos = add_bos,
                    embeddings = embeddings[idx]
                ) for p_ in p]
            else:
                assert False, "Unexpected type in prompt"

            if sampler is None or isinstance(sampler, Sampler):
                p_sampler = sampler
            elif isinstance(sampler, list):
                assert len(sampler) == len(prompts)
                p_sampler = sampler[idx]
            else:
                assert False, "Unexpected sampler type"

            job = Job(
                input_ids = input_ids,
                max_new_tokens = max_new_tokens,
                min_new_tokens = min_new_tokens,
                seed = seed,
                stop_conditions = stop_conditions,
                sampler = p_sampler,
                filters = filters[idx] or [],
                token_healing = token_healing,
                decode_special_tokens = decode_special_tokens,
                embeddings = embeddings[idx] or [],
                max_rq_tokens = max_rq_tokens,
                stop_on_loop = stop_on_loop,
            )

            if seed is not None: seed += 1

            serial = self.enqueue(job)
            order[serial] = idx

        # Collect outputs until all jobs finish
        completions = [""] * batch_size
        last_results = [None] * batch_size

        while self.num_remaining_jobs():
            results = self.iterate()

            for r in results:
                idx = order[r["serial"]]
                if r["stage"] == "error":
                    # A per-job failure was contained by reap_failed_job; surface the
                    # original exception to this caller rather than returning a silently
                    # truncated completion. Jobs from the same batch that are still in
                    # flight are left to the generator's normal queue handling.
                    raise r["error"]
                if r["stage"] == "streaming":
                    text = r.get("text", "")
                    completions[idx] += text
                if r["eos"]:
                    last_results[idx] = r
            if abort_event is not None and abort_event.is_set():
                self.clear_queue()
                return None

        # Return results
        if not completion_only:
            completions = [(p if isinstance(p, str) else p[0]) + c for p, c in zip(prompts, completions)]

        if not isinstance(prompt, list):
            completions = completions[0]
            last_results = last_results[0]

        if return_last_results:
            return completions, last_results
        else:
            return completions
