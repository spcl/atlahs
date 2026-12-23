def events_list_equal(events_list_1, events_list_2):
    if len(events_list_1) != len(events_list_2):
        return 0
    
    
    num_events = len(events_list_1)
    for i in range(num_events):
        if events_list_1[i]['event_type'] != events_list_2[i]['gpu_event_type']:
            if not (events_list_1[i]['event_type'] == 'GroupColl' and events_list_1[i]['coll_type'] == events_list_2[i]['gpu_event_type']):
                if not (events_list_1[i]['event_type'] == 'GroupP2P' and events_list_2[i]['gpu_event_type'] == 'SendRecv'):
                    return 0
            
    return 1

def _launch_matches(events, kernels):
    # GPU execution can be delayed. Compare the CPU launch with the NVTX
    # launch range, never with the GPU execution interval.
    for event, kernel in zip(events, kernels):
        start = event.get('ts_kernel_start')
        end = event.get('ts_kernel')
        launch = kernel.get('ts_launch')
        if None not in (start, end, launch) and not start <= launch <= end:
            return False
    return True


def _match_streams(streams, kernels, location):
    candidates = {}
    for sid, events in streams.items():
        if not events:
            continue
        options = {kid for kid, seq in kernels.items()
                   if events_list_equal(events, seq)
                   and (len(streams) == 1 or 'logical_stream' not in seq[0]
                        or seq[0]['logical_stream'] == int(sid))}
        if len(options) > 1:
            options = {kid for kid in options if _launch_matches(events, kernels[kid])}
        candidates[sid] = options

    # Resolve forced assignments before copying any timestamps. Never choose
    # between indistinguishable streams based on dictionary iteration order.
    matches = {}
    while candidates:
        sid = min(candidates, key=lambda key: len(candidates[key]))
        options = candidates.pop(sid)
        if len(options) != 1:
            reason = 'ambiguous' if options else 'no available'
            raise ValueError(f'{location}, streamId: {sid}: {reason} CUPTI stream '
                             f'match (candidates: {sorted(options)})')
        kid = next(iter(options))
        matches[sid] = kid
        for remaining in candidates.values():
            remaining.discard(kid)
    return matches


def merge_nsys_events(nccl_events, cupti_kernel_results, comm_info):
    for rank, gpus in nccl_events.items():
        for gpu, streams in gpus.items():
            kernels = cupti_kernel_results[rank][gpu]
            location = f'goal_rank: {rank}, gpuId: {gpu}'
            for sid, kid in _match_streams(streams, kernels, location).items():
                for event, kernel in zip(streams[sid], kernels[kid]):
                    event['ts_gpu_start'] = kernel['ts_gpu_start']
                    event['ts_gpu_end'] = kernel['ts_gpu_end']
                print(f'{location}, streamId: {sid}, gpu_streamId: {kid}, num_events: {len(streams[sid])}')
    return nccl_events


def check_events_pair(events):
    events_pair = {}

    for goal_rank, goal_events in events.items():
        events_pair[goal_rank] = {}
        for gpuId, gpu_events in goal_events.items():
            events_pair[goal_rank][gpuId] = {}
            for streamId, stream_events in gpu_events.items():
                for event in stream_events:
                    if event['event_type'] not in events_pair[goal_rank][gpuId]:
                        events_pair[goal_rank][gpuId][event['event_type']] = {}

                    if event['commId'] not in events_pair[goal_rank][gpuId][event['event_type']]:
                        events_pair[goal_rank][gpuId][event['event_type']][event['commId']] = []

                    if streamId not in events_pair[goal_rank][gpuId][event['event_type']][event['commId']]:
                        events_pair[goal_rank][gpuId][event['event_type']][event['commId']].append(streamId)

    return events_pair

# def expand_group_events(events):
#     expanded_events = {}

#     for goal_rank, goal_events in events.items():
#         expanded_events[goal_rank] = {}
#         for gpuId, gpu_events in goal_events.items():
#             expanded_events[goal_rank][gpuId] = {}
#             for streamId, stream_events in gpu_events.items():
#                 expanded_events[goal_rank][gpuId][streamId] = []
#                 for event in stream_events:
#                     if event['event_type'] == 'GroupColl':
#                         for coll_event in event['coll_events']:
#                             expanded_events[goal_rank][gpuId][streamId].append(
#                                 {
#                                     'event_type': event['coll_type'],
#                                     'commId': event['commId'],
#                                     'comm_index': event['comm_index'],
#                                     'streamId': event['streamId'],
#                                     'my_rank': event['my_rank'],
#                                     'gpuId': event['gpuId'],
#                                     'ts_start': event['ts_start'],
#                                     'algorithm': coll_event['algorithm'],
#                                     'protocol': coll_event['protocol'],
#                                     'data_size': coll_event['data_size'],
#                                     'type_size': coll_event['type_size'],
#                                     'root': coll_event['root'],
#                                     'red_op': coll_event['red_op'],
#                                     'seq': coll_event['seq'],
#                                     'chunkSteps': coll_event['chunkSteps'],
#                                     'sliceSteps': coll_event['sliceSteps'],
#                                     'stepSize': coll_event['stepSize'],
#                                     'elems': coll_event['elems'],
#                                     'ts_end': event['ts_end'],
#                                     'ts_kernel': event['ts_kernel'],
#                                     'ts_gpu_start': event['ts_gpu_start'],
#                                     'ts_gpu_end': event['ts_gpu_end']
#                                 }
#                             )
                    
#                     elif event['event_type'] == 'GroupP2P':
#                         for p2p_event in event['P2P_events']:
#                             expanded_events[goal_rank][gpuId][streamId].append(
#                                 {
#                                     'event_type': p2p_event['p2p_type'],
#                                     'commId': event['commId'],
#                                     'comm_index': event['comm_index'],
#                                     'streamId': event['streamId'],
#                                     'my_rank': event['my_rank'],
#                                     'gpuId': event['gpuId'],
#                                     'ts_start': event['ts_start'],
#                                     'peer_rank': p2p_event['peer_rank'],
#                                     'protocol': p2p_event['protocol'],
#                                     'countHi32': p2p_event['countHi32'],
#                                     'countLo32': p2p_event['countLo32'],
#                                     'chunkSize': p2p_event['chunkSize'],
#                                     'count': p2p_event['count'],
#                                     'data_size': p2p_event['count'],
#                                     'seq': p2p_event['seq'],
#                                     'ts_end': event['ts_end'],
#                                     'ts_kernel': event['ts_kernel'],
#                                     'ts_gpu_start': event['ts_gpu_start'],
#                                     'ts_gpu_end': event['ts_gpu_end']
#                                 }
#                             )

#                     else:
#                         expanded_events[goal_rank][gpuId][streamId].append(event)

#     for goal_rank, goal_events in expanded_events.items():
#         for gpuId, gpu_events in goal_events.items():
#             for streamId, stream_events in gpu_events.items():
#                 print(f'goal_rank: {goal_rank}, gpuId: {gpuId}, streamId: {streamId}, num_events: {len(expanded_events[goal_rank][gpuId][streamId])}')

#     return expanded_events

def get_events_parallel_group(nccl_events):
    nccl_events_group = {}

    for goal_rank, goal_events in nccl_events.items():
        nccl_events_group[goal_rank] = {}
        for gpuId, gpu_events in goal_events.items():
            nccl_events_group[goal_rank][gpuId] = {}
            for streamId, stream_events in gpu_events.items():
                nccl_events_group[goal_rank][gpuId][streamId] = []
                for event_index, event in enumerate(stream_events):
                    if event['event_type'] == 'GroupColl':
                        events_group = {}    
                        events_group['events'] = []
                        events_group['ts_group_host_start'] = event['ts_start']
                        events_group['ts_group_gpu_start'] = event['ts_gpu_start']
                        events_group['ts_group_gpu_end'] = event['ts_gpu_end']

                        for coll_event in event['coll_events']:
                            events_group['events'].append(
                                {
                                    'event_type': event['coll_type'],
                                    'commId': event['commId'],
                                    'comm_index': event['comm_index'],
                                    'streamId': event['streamId'],
                                    'my_rank': event['my_rank'],
                                    'gpuId': event['gpuId'],
                                    'ts_start': event['ts_start'],
                                    'algorithm': coll_event['algorithm'],
                                    'protocol': coll_event['protocol'],
                                    'data_size': coll_event['data_size'],
                                    'type_size': coll_event['type_size'],
                                    'root_rank': coll_event['root_rank'],
                                    'red_op': coll_event['red_op'],
                                    'seq': coll_event['seq'],
                                    'chunkSteps': coll_event['chunkSteps'],
                                    'sliceSteps': coll_event['sliceSteps'],
                                    'stepSize': coll_event['stepSize'],
                                    'elems': coll_event.get('elems', []),
                                    'ts_end': event['ts_end'],
                                    'ts_kernel': event['ts_kernel'],
                                    'ts_gpu_start': event['ts_gpu_start'],
                                    'ts_gpu_end': event['ts_gpu_end']
                                }
                            )

                        nccl_events_group[goal_rank][gpuId][streamId].append(events_group)

                    elif event['event_type'] == 'GroupP2P':
                        events_group = {}    
                        events_group['events'] = []
                        events_group['ts_group_host_start'] = event['ts_start']
                        events_group['ts_group_gpu_start'] = event['ts_gpu_start']
                        events_group['ts_group_gpu_end'] = event['ts_gpu_end']

                        for p2p_event in event['P2P_events']:
                            events_group['events'].append(
                                {
                                    'event_type': p2p_event['p2p_type'],
                                    'commId': event['commId'],
                                    'comm_index': event['comm_index'],
                                    'streamId': event['streamId'],
                                    'my_rank': event['my_rank'],
                                    'gpuId': event['gpuId'],
                                    'ts_start': event['ts_start'],
                                    'peer_rank': p2p_event['peer_rank'],
                                    'protocol': p2p_event['protocol'],
                                    'countHi32': p2p_event['countHi32'],
                                    'countLo32': p2p_event['countLo32'],
                                    'chunkSize': p2p_event['chunkSize'],
                                    'count': p2p_event['count'],
                                    'data_size': p2p_event['count'],
                                    'seq': p2p_event['seq'],
                                    'ts_end': event['ts_end'],
                                    'ts_kernel': event['ts_kernel'],
                                    'ts_gpu_start': event['ts_gpu_start'],
                                    'ts_gpu_end': event['ts_gpu_end']
                                }
                            )

                        nccl_events_group[goal_rank][gpuId][streamId].append(events_group)

                    else: 
                        events_group = {}    
                        events_group['events'] = []
                        events_group['ts_group_host_start'] = event['ts_start']
                        events_group['ts_group_gpu_start'] = event['ts_gpu_start']
                        events_group['ts_group_gpu_end'] = event['ts_gpu_end']

                        events_group['events'].append(event)

                        nccl_events_group[goal_rank][gpuId][streamId].append(events_group)

    return nccl_events_group
