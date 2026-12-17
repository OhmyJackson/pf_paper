using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Numerics;
using System.Security.Cryptography;

public static class Recover {
 record struct Arc(int u,int v,long w,long len,int id);
 public static void City(string root,string city,string dest){
  string graph=Path.Combine(root,"node_cost",city,"graph.txt"), old=Path.Combine(root,"all_od",city);
  string lengths=Path.Combine(root,"ri_length",city);
  if(Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(graph)))!=File.ReadAllText(old+"/graph.sha256").Trim())throw new Exception("Graph hash");
  var lines=File.ReadAllLines(graph);var header=lines[0].Split(' ');int n=int.Parse(header[0]),m=int.Parse(header[1]);
  var lens=File.ReadAllLines(lengths+"/lengths.txt").Select(long.Parse).ToArray();
  var arcs=lines.Skip(1).Select(line=>{var z=line.Split(' ').Select(long.Parse).ToArray();int i=(int)z[3];return new Arc((int)z[0],(int)z[1],z[2],lens[i],i);}).ToArray();
  var ins=Enumerable.Range(0,n).Select(_=>new List<Arc>()).ToArray();var outs=Enumerable.Range(0,n).Select(_=>new List<Arc>()).ToArray();
  foreach(var e in arcs){ins[e.v].Add(e);outs[e.u].Add(e);}
  Directory.CreateDirectory(dest);using var costs=new BinaryWriter(File.Create(dest+"/cost.i64"));using var meters=new BinaryWriter(File.Create(dest+"/length.i64"));
  const long inf=long.MaxValue/4;int words=(n+63)/64;
  var parent=new int[n];var tin=new int[n];var end=new int[n];var visit=new int[n];var mark=new int[n];int stamp=0;
  var children=Enumerable.Range(0,n).Select(_=>new List<int>()).ToArray();var source=new ulong[n*words];var pq=new PriorityQueue<int,long>();
  for(int start=0;start<n;start+=32){
   string name=start.ToString("D4")+".bin";using var f=new BinaryReader(File.OpenRead(old+"/"+name));
   if(f.ReadInt32()!=start)throw new Exception();int stop=f.ReadInt32();f.ReadInt32();if(f.ReadInt32()!=m)throw new Exception();
   f.BaseStream.Position=24+8*m;var cuts=Enumerable.Range(0,m).Select(_=>f.ReadInt32()).ToArray();
   var keys=Enumerable.Range(0,m).Select(_=>new int[f.ReadInt32()]).ToArray();var ix=new int[m];var cutFound=new int[m];
   for(int t=start;t<stop;t++){
    var h=Enumerable.Repeat(inf,n).ToArray();var len=new long[n];var order=new List<int>();Array.Clear(source);Array.Fill(parent,-1);
    foreach(var list in children)list.Clear();h[t]=0;pq.Enqueue(t,0);
    while(pq.TryDequeue(out int v,out long d)){
     if(d!=h[v])continue;order.Add(v);foreach(var a in ins[v]){
      long z=d+a.w,l=len[v]+a.len;
      if(z<h[a.u]){h[a.u]=z;len[a.u]=l;parent[a.u]=a.id;pq.Enqueue(a.u,z);}
      else if(z==h[a.u])len[a.u]=Math.Min(len[a.u],l);
     }
    }
    for(int s=0;s<n;s++){costs.Write(h[s]==inf?-1L:h[s]);meters.Write(h[s]==inf?-1L:len[s]);if(parent[s]>=0)children[arcs[parent[s]].v].Add(s);}
    int clock=0;void Walk(int v){tin[v]=clock;visit[clock++]=v;foreach(int s in children[v])Walk(s);end[v]=clock;}Walk(t);
    for(int p=order.Count-1;p>=0;p--){
     int u=order[p],off=u*words;source[off+u/64]|=1UL<<(u%64);
     foreach(var a in outs[u]){
      if(a.w+h[a.v]!=h[u])continue;int ei=a.id;bool check=cuts[ei]>0&&parent[u]==ei;
      if(check){
       stamp++;int lo=tin[u],hi=end[u];var queue=new Queue<int>();
       for(int j=lo;j<hi;j++){
        int s=visit[j];if(outs[s].Any(b=>b.id!=ei&&h[b.v]!=inf&&(tin[b.v]<lo||tin[b.v]>=hi))){mark[s]=stamp;queue.Enqueue(s);}
       }
       while(queue.TryDequeue(out int v))foreach(var b in ins[v])
        if(b.id!=ei&&h[b.u]!=inf&&tin[b.u]>=lo&&tin[b.u]<hi&&mark[b.u]!=stamp){mark[b.u]=stamp;queue.Enqueue(b.u);}
      }
      for(int j=0;j<words;j++){ulong mask=source[off+j];source[a.v*words+j]|=mask;
       while(mask!=0){int s=64*j+BitOperations.TrailingZeroCount(mask);mask&=mask-1;
        if(check&&tin[s]>=tin[u]&&tin[s]<end[u]&&mark[s]!=stamp)cutFound[ei]++;
        else keys[ei][ix[ei]++]=t*n+s;
       }
      }
     }
    }
   }
   if(!ix.SequenceEqual(keys.Select(a=>a.Length))||!cuts.SequenceEqual(cutFound))throw new Exception("Observation alignment");
   using var writer=new BinaryWriter(File.Create(dest+"/"+name));
   foreach(var key in keys)writer.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(key.AsSpan()));
  }
 }
}
